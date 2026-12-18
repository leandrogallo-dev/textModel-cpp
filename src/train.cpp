#include "model.h"
#include <chrono>

using namespace std;

int main()
{
    string path = "dataset/wikipedia_es.bin";
    ifstream f(path, ios::binary | ios::ate);
    if (!f) { 
        cerr << "Error al abrir " << path << "\n";
        return 1;
    }
    size_t bytes = f.tellg();
    f.seekg(0, ios::beg);
    vector<uint16_t> data(bytes / sizeof(uint16_t)); // load tokens from wikipedia_es
    f.read(reinterpret_cast<char*>(data.data()), bytes);
    
    // CONSTANTES ESTANDAR
    const int total_steps = 10000; 
    const int warmup_steps = 200;
    const int grad_accum = 4;       // batch efectivo = grad_accum * seq_len
    const float lr_max = 3e-4f;
    const float lr_min = 3e-5f;
    const float max_grad_norm = 1.0f;
    const int log_every = 50;
    const int save_every = 500;

    GPT model; // modelo
    AdamW opt; // optimiser 
    auto P = model.params(); // parametros
    vector<AdamW::State> states(P.size());

    uniform_int_distribution<size_t> dist_pos(0, data.size() - seq_len - 2); // para valores random
    vector<int> ids(seq_len);
    vector<int> targets(seq_len);

    vector<float> loss_perstep(total_steps); // para hacer una grafica del loss por step

    auto t0 = chrono::steady_clock::now();

    // bucle de entrenamiento (train)
    for (int step = 0; step < total_steps; ++step) {
        model.zero_grad(); // reset de gradientes por step
        float step_loss = 0.0f;

        // micro-batches con gradient accumulation
        for (int b = 0; b < grad_accum; ++b) {
            size_t start = dist_pos(gen);
            for (int i = 0; i < seq_len; ++i) {
                ids[i] = data[start + i];
                targets[i] = data[start + i + 1];
            }

            float loss = model.forward(ids.data(), targets.data(), seq_len); // calculo el loss con forward GPT 
            step_loss += loss / grad_accum; // loss por step
            
            loss_perstep[step] = step_loss;

            model.backward(targets.data(), 1.0f / grad_accum, seq_len); // vuelve para atras
        }

        // gradient clipping + Learning Rate Cosine Schedule + AdamW
        float grad_norm = opt.clip_grad_norm(P, max_grad_norm);
        float lr = opt.lr_schedule(step, warmup_steps, total_steps, lr_max, lr_min);

        opt.beginStep();
        for (size_t i = 0; i < P.size(); ++i)
            opt.update(*P[i].first.first, *P[i].first.second, states[i], lr, P[i].second);
        
        if (step % log_every == 0 || step == total_steps - 1) {
            auto t1 = chrono::steady_clock::now();
            double secs = chrono::duration<double>(t1 - t0).count();
            cout << "step " << step << "/" << total_steps
                 << " | loss: " << step_loss
                 << " | lr: " << lr
                 << " | grad_norm: " << grad_norm
                 << " | time: " << secs << "s"
                 << " | " << (((total_steps - step) / log_every) * secs) / 60.0f << "min left\n";
            t0 = t1;
        }

        if ((step + 1) % save_every == 0 || step == total_steps - 1) {
            model.save("model.bin");
            cout << "-> Checkpoint guardado en model.bin\n";
        }
    }


    return 0;
}

// g++ -O3 -march=native -fopenmp -fassociative-math -fno-signed-zeros -fno-trapping-math \
    -std=c++17 -I/usr/include/openblas src/train.cpp -o train -lopenblas && ./train
