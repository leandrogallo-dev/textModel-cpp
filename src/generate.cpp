#include "model.h"

#include <nlohmann/json.hpp>
#include <cstdlib>
#include <string>
using json = nlohmann::json;

// ---------------------------------------------------------------------------
// Muestreo con temperatura + top-k:  p_k = exp(z_k / tau) / sum_j exp(z_j / tau)
// ---------------------------------------------------------------------------
int sample_top_k(const float* logits, int V, float temperature, int top_k) {
    if (temperature <= 0.0f)                       // greedy
        return (int)(max_element(logits, logits + V) - logits);

    vector<pair<float, int>> items(V);
    for (int i = 0; i < V; ++i)
        items[i] = {logits[i] / temperature, i};

    if (top_k > 0 && top_k < V) {
        partial_sort(items.begin(), items.begin() + top_k, items.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
        items.resize(top_k);
    }

    float max_l = items[0].first;
    for (auto& it : items) max_l = max(max_l, it.first);

    vector<float> probs(items.size());
    float sum = 0.0f;
    for (size_t i = 0; i < items.size(); ++i) {
        probs[i] = expf(items[i].first - max_l);
        sum += probs[i];
    }

    uniform_real_distribution<float> u(0.0f, sum);
    float r = u(gen), acc = 0.0f;
    for (size_t i = 0; i < items.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return items[i].second;
    }
    return items.back().second;
}

// ---------------------------------------------------------------------------
// Decodificacion byte-level
// el vocab guarda cada byte como un caracter unicode imprimible ("Ġ" = espacio,
// "Ċ" = salto de linea, "Ã³" = los 2 bytes de "ó"). invertir ese mapeo.
// ---------------------------------------------------------------------------
vector<int> build_unicode_to_byte() {
    vector<int> table(324, -1);
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (printable) table[b] = b;
        else           table[256 + n++] = b;
    }
    return table;
}

string token_to_bytes(const string& tok, const vector<int>& u2b) {
    string out;
    for (size_t i = 0; i < tok.size();) {
        unsigned char c = tok[i];
        int cp, len;
        if (c < 0x80)              { cp = c; len = 1; }
        else if ((c >> 5) == 0x6)  { cp = ((c & 0x1F) << 6)  | (tok[i + 1] & 0x3F); len = 2; }
        else if ((c >> 4) == 0xE)  { cp = ((c & 0x0F) << 12) | ((tok[i + 1] & 0x3F) << 6) | (tok[i + 2] & 0x3F); len = 3; }
        else                       { cp = ((c & 0x07) << 18) | ((tok[i + 1] & 0x3F) << 12) | ((tok[i + 2] & 0x3F) << 6) | (tok[i + 3] & 0x3F); len = 4; }
        i += len;
        if (cp < (int)u2b.size() && u2b[cp] >= 0) out.push_back((char)u2b[cp]);
    }
    return out;
}

vector<int> encode_with_python(const string& text) {
    { ofstream f("prompt.txt", ios::binary); f << text; }
    if (system("python3 src/encode.py prompt.txt > prompt_ids.txt") != 0) {
        cerr << "No se pudo ejecutar src/encode.py (necesita python3 y la libreria `tokenizers`)\n";
        return {};
    }
    ifstream in("prompt_ids.txt");
    vector<int> ids;
    int x;
    while (in >> x) ids.push_back(x);
    return ids;
}

int main(int argc, char** argv) {
    string prompt         = argc > 1 ? argv[1] : "";
    const int max_new     = argc > 2 ? atoi(argv[2]) : 200;
    const float temperature = argc > 3 ? (float)atof(argv[3]) : 0.8f;
    const int top_k       = argc > 4 ? atoi(argv[4]) : 40;
    unsigned s            = argc > 5 ? (unsigned)atoi(argv[5]) : random_device{}();
    gen.seed(s);                                   // sin esto, gen usa siempre la semilla 42

    GPT model;
    if (!model.load("model.bin")) { cerr << "No se pudo cargar model.bin\n"; return 1; }

    ifstream archivo("dataset/tokenizer.json");
    if (!archivo.is_open()) { cerr << "No se pudo abrir dataset/tokenizer.json\n"; return 1; }
    json tk;
    archivo >> tk;

    const auto& vocab = tk.at("model").at("vocab");
    vector<string> id2tok(vocab_size);
    for (const auto& [clave, valor] : vocab.items()) {
        int id = valor.get<int>();
        if (id >= 0 && id < vocab_size) id2tok[id] = clave;
    }
    const int eot = vocab.at("<|eot|>").get<int>();
    const vector<int> u2b = build_unicode_to_byte();

    vector<int> context = {eot};
    if (!prompt.empty()) {
        vector<int> ids = encode_with_python(prompt);
        if (ids.empty()) return 1;
        context.insert(context.end(), ids.begin(), ids.end());
    }

    vector<int> window(seq_len, 0);
    vector<float> H, H_sig, H_hat, logits(vocab_size);

    cout << prompt << flush;
    for (int step = 0; step < max_new; ++step) {
        int len    = (int)context.size();
        int start  = max(0, len - seq_len);
        int active = len - start;

        fill(window.begin(), window.end(), 0);
        for (int i = 0; i < active; ++i) window[i] = context[start + i];

        model.emb.forward(window.data(), H);
        for (auto& blk : model.blocks) {
            blk.forward(H.data(), H_sig, seq_len);
            H = move(H_sig);
        }
        model.ln_f.forward(H.data(), H_hat);

        // logits solo de la ultima posicion valida: (1 x d) . E^T  ->  (1 x V)
        logits.assign(vocab_size, 0.0f);
        matrixMultABt(&H_hat[(active - 1) * dim_model], model.emb.E.data(), logits.data(), 1, dim_model, vocab_size);


        const float rep_penalty = 1.15f;
        int lookback = max(0, (int)context.size() - 64);
        vector<bool> seen(vocab_size, false);
        for (int i = lookback; i < (int)context.size(); ++i) {
            int id = context[i];
            if (seen[id]) continue;
            seen[id] = true;
            if (logits[id] > 0.0f) logits[id] /= rep_penalty;
            else                   logits[id] *= rep_penalty;
        }

        int next = sample_top_k(logits.data(), vocab_size, temperature, top_k);
        if (next == eot) break;
        context.push_back(next);

        cout << token_to_bytes(id2tok[next], u2b) << flush;
    }
    cout << "\n";
    return 0;
}

// g++ -O3 -march=native -DNDEBUG -std=c++17 -I/usr/include/openblas src/generate.cpp -o generate -lopenblas && ./generate "La historia de Argentina" 200 0.65 20
// ./generate ["prompt"] [max_tokens] [temperatura] [top_k]