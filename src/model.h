#pragma once
#include <iostream>
#include <vector>
#include <random>
#include <cmath>     // expf, logf, sqrtf
#include <algorithm> // fill, max
#include <fstream>
#include <istream>
#include <openblas/cblas.h> // matrix optimized mults

using namespace std;

constexpr int dim_model     = 256;                   // ancho del modelo $d$
constexpr int num_layers    = 4;                     // profundidad $L$
constexpr int num_heads     = 8;                     // cabezas de atención $Heads$
constexpr int dim_head      = dim_model / num_heads; // tamaño o dimension de cada cabeza $d_h$
constexpr int seq_len       = 256;                   // longitud de contexto $T$
constexpr int vocab_size    = 8192;                  // cantidad de tokens distintos $V$
constexpr int dim_ff        = 704;                   // SwiGLU
constexpr unsigned int seed = 42;                    // randiom seed

static_assert(dim_model % num_heads == 0, "los canales (d) deben ser divisible por numero de cabezas (Heads). ");
inline mt19937 gen{seed}; // generador global

inline void matrixMultAB(const float* A, const float* B, float* C, int row_len, int k, int n) { cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, row_len, n, k, 1.0f, A, k, B, n, 1.0f, C, n); } // $C = A \times B$
inline void matrixMultAtB(const float* A, const float* B, float* C, int row_len, int k, int n) { cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, k, n, row_len, 1.0f, A, k, B, n, 1.0f, C, n); }  // $C = A^{\top} \times B$ 
inline void matrixMultABt(const float* A, const float* B, float* C, int row_len, int n, int k) { cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, row_len, k, n, 1.0f, A, n, B, n, 1.0f, C, k); }  // $C = A \times B^{\top}$ 
// con openblas paso de 70.4ms avg a 22.3ms avr

struct TokenEmbedding {
    //  $E = Embedding $ $$\boxed{E \in \mathbb{R}^{V\times d}, \qquad E_{v,j}\sim\mathcal{N}(0,\,0.02^{2})}$$
    
    vector<float> E, dE;
    vector<int> tokens_cache;

    TokenEmbedding() {
        E.resize(vocab_size * dim_model);
        dE.resize(vocab_size * dim_model);

        normal_distribution<float> dist{0.0f, 0.02f};
        for (float& e : E) 
            e = dist(gen);
    }

    void forward(const int* tokens, vector<float>& output) {
        tokens_cache.assign(tokens, tokens + seq_len);
        output.resize(seq_len * dim_model);

        for (int i = 0; i < seq_len; ++i) { // $$\boxed{Z_{ij} = E_{t_i,\,j}}$$
            int t_i = tokens[i];

            const float* E_row = &E[t_i * dim_model];
            float* Z_row = &output[i * dim_model];

            for (int j = 0; j < dim_model; ++j)
                Z_row[j] = E_row[j];                 
        }
    }

    void backward(const float* d_output) { // $$\boxed{dE_{t_i,\,j} \mathrel{+}= dZ_{ij}}$$
        for (int i = 0; i < seq_len; ++i) {
            int t_i = tokens_cache[i];

            const float* dZ_row = d_output + i * dim_model;
            float* dE_row = &dE[t_i * dim_model];
            
            for (int j = 0; j < dim_model; ++j)
                dE_row[j] += dZ_row[j];
        }
    }

    void zero_grad() {
        fill(dE.begin(), dE.end(), 0.0f);
    }
};

struct RMSNormalization {
    // Para cada fila $i$ (un token) de $X\in\mathbb{R}^{T\times d}$

    vector<float> gamma, dgamma;
    vector<float> x_hat;
    vector<float> r_cache;
    const float epsilon = 1e-5f;
    

    RMSNormalization() {
        gamma.assign(dim_model, 1.0f);
        dgamma.assign(dim_model, 0.0f);
        x_hat.resize(seq_len * dim_model);
        r_cache.resize(seq_len);
    }

    void forward(const float* x, vector<float>& output) {    
        output.resize(seq_len * dim_model);

        for (int i = 0; i < seq_len; ++i) {
            float sum_sq = 0.0f;
            const float* x_i = x + i * dim_model;
            float* xhat_i = &x_hat[i * dim_model]; // $$\boxed{r_i = \frac{1}{\sqrt{\dfrac{1}{d}\displaystyle\sum_{k=1}^{d} x_{ik}^{2} + \varepsilon}}, \qquad \varepsilon\approx 10^{-5}}$$
            float* y_i = &output[i * dim_model];

            for (int j = 0; j < dim_model; ++j) 
                sum_sq += x_i[j] * x_i[j];
            
            float r_i = 1.0f / sqrtf(sum_sq / dim_model + epsilon); 
            r_cache[i] = r_i;
            
            for (int j = 0; j < dim_model; ++j) {  // $$\boxed{\hat{x}_{ij} = x_{ij}\,r_i, \qquad y_{ij} = \gamma_j\,\hat{x}_{ij}}$$
                xhat_i[j] = x_i[j] * r_i;
                y_i[j] = gamma[j] * xhat_i[j];     // $\gamma\in\mathbb{R}^{d}$ (inicializado en 1).
            }
        }
    }

    vector<float> backward(const float* G) {
        
        // dado $G=\dfrac{\partial L}{\partial Y}$
        /*
            

            $$\boxed{\frac{\partial r_i}{\partial x_{ij}} = -\frac{r_i^{3}\,x_{ij}}{d}}$$



            $$\boxed{\frac{\partial L}{\partial x_{ij}} = r_i\,g_{ij} - \frac{r_i^{3}\,x_{ij}}{d}\sum_{k} g_{ik}\,x_{ik} = r_i\left(g_{ij} - \hat{x}_{ij}\cdot\frac{1}{d}\sum_{k=1}^{d} g_{ik}\,\hat{x}_{ik}\right)}$$

            
            El primer término es el camino directo ($\hat{x}=xr$ con $r$ fijo),
            y el segundo es el efecto de que $r_i$ cambia cuando se mueve $x_{ij}$.
        */
        
        vector<float> dX(seq_len * dim_model);

        float sum_gr = 0.0f;
        for (int i = 0; i < seq_len; ++i) {             
            const float* g_i = &G[i * dim_model];
            const float* xhat_i = &x_hat[i * dim_model];
            float* dx_i = &dX[i * dim_model];

            float s = 0.0f;
            for (int j = 0; j < dim_model; ++j) { // $$\boxed{\frac{\partial L}{\partial \gamma_j} = \sum_{i=1}^{T} G_{ij}\,\hat{x}_{ij}}$$
                dgamma[j] += g_i[j] * xhat_i[j];
                s += g_i[j] * gamma[j] * xhat_i[j];
            }
            s /= dim_model;                       // $$\boxed{s_i = \frac{1}{d}\sum_{k=1}^{d} G_{ik}\,\gamma_k\,\hat{x}_{ik}}$$

            for (int j = 0; j < dim_model; ++j)
                dx_i[j] = r_cache[i] * (g_i[j] * gamma[j] - xhat_i[j] * s); //        $$\boxed{\frac{\partial L}{\partial x_{ij}} = r_i\Big(g_{ij}\gamma_j\ - \hat{x}_{ij}\,s_i\Big)}$$
        }

        return dX;
    }

    

    void zero_grad() {
        fill(dgamma.begin(), dgamma.end(), 0.0f);
    }
};

struct Softmax {
    // con CrossEntropy
    vector<float> probs;

    Softmax() {}

    float forward(const float* x, const int* targets) { // $$\boxed{y_k = \frac{e^{z_k-M}}{\sum_{j=1}^{n} e^{z_j-M}}}$$
        probs.resize(seq_len * vocab_size);
        float loss = 0.0f;

        for (int i = 0; i < seq_len; ++i) {
            const float* x_i = x + i * vocab_size;
            float* y_i = &probs[i * vocab_size];
            
            float M = x_i[0];
            for (int j = 1; j < vocab_size; ++j)
                M = max(M, x_i[j]);
            
            float sum_exp = 0.0f;
            for (int j = 0; j < vocab_size; ++j) {
                y_i[j] = expf(x_i[j] - M);
                sum_exp += y_i[j];
            }

            // loss
            loss += -x_i[targets[i]] + M + logf(sum_exp); // $$\boxed{\ell_i = -z_{i,t_i} + M_i + \log\sum_{j=1}^{V} e^{z_{ij}-M_i}}$$
        

            float inv = 1.0f / sum_exp;
            for (int j = 0; j < vocab_size; ++j) // normalizar -> probabilidades
                y_i[j] *= inv;    
        } 

        return loss / seq_len;
    }

    vector<float> backward(const int* targets, float scale = 1.0f) { // dado $dA_{ij}=\dfrac{\partial L}{\partial A_{ij}}$
        
        
        // $$\boxed{\frac{\partial L}{\partial z_{ik}} = \frac{1}{B\,T}\Big(y_{ik} - \mathbb{1}[k=t_i]\Big)}$$
    
        vector<float> d = probs; 

        float sum = 0.0f;
        for (int i = 0; i < seq_len; ++i)
            d[i * vocab_size + targets[i]] -= 1.0f;
        
        float s = scale / seq_len; // scale = 1/B
        for (float& p : d)
            p *= s;

        return d;
    }
};

struct RoPE {
    
    const int half = dim_head / 2;
    vector<float> cos_t, sin_t;
    
    RoPE() {
        cos_t.resize(seq_len * half);
        sin_t.resize(seq_len * half);
        for (int i = 0; i < seq_len; ++i) {
            for (int m = 0; m < half; ++m) {
                float theta = powf(10000, (-2.0f * m) / dim_head); // $$\boxed{\theta_m = 10000^{-2m/d_h}, \qquad m=0,1,\dots,\tfrac{d_h}{2}-1}$$
                cos_t[i * half + m] = cosf(i * theta);
                sin_t[i * half + m] = sinf(i * theta);
            }
        }
    }

    void forward(float* v, int pos) {
        /*
            Cada vector de $d_h$ dimensiones se parte en parejas $(x_{2m},\,x_{2m+1})$. 
            Para un token en la posición $p$, cada pareja se rota un ángulo $p\,\theta_m$: $$\boxed{\begin{pmatrix} y_{2m} \\ y_{2m+1} \end{pmatrix} = \begin{pmatrix} \cos p\theta_m & -\sin p\theta_m \\ \sin p\theta_m & \cos p\theta_m \end{pmatrix}\begin{pmatrix} x_{2m} \\ x_{2m+1} \end{pmatrix}}$$


            Elemento por elemento, con $c=\cos p\theta_m$ y $s=\sin p\theta_m$: $$\boxed{y_{2m} = x_{2m}\,c - x_{2m+1}\,s, \qquad y_{2m+1} = x_{2m}\,s + x_{2m+1}\,c}$$
        */

        for (int m = 0; m < half; ++m) {
            float c = cos_t[pos * half + m], s = sin_t[pos * half + m];
            float a = v[2*m], b = v[2*m + 1];
            v[2*m] = a * c - b * s;
            v[2*m + 1] = a * s + b * c;
        }
    }

    void backward(float* dv, int pos) {
        for (int m = 0; m < half; ++m) {
            float c = cos_t[pos * half + m], s = sin_t[pos * half + m];
            float a = dv[2*m], b = dv[2*m + 1];
            dv[2*m] =  a * c + b * s;
            dv[2*m + 1] = -a * s + b * c;
        }
    }
};

struct Linear {
    int dim_in, dim_out;
    vector<float> W, dW;
    const float* x_cache;
    int rows_cache = 0;

    Linear(int dim_in, int dim_out) : dim_in(dim_in), dim_out(dim_out) {
        W.resize(dim_in * dim_out);
        dW.resize(dim_in * dim_out, 0.0f);

        normal_distribution<float> dist{0.0f, 0.02f};
        for (float& w : W)
            w = dist(gen);
    }

    void forward(const float* x, vector<float>& output, int rows) { // $$\boxed{Y = XW, \qquad Y_{ij} = \sum_{k=1}^{d_{in}} X_{ik}\,W_{kj}}$$
        x_cache = x; 
        rows_cache = rows;
        output.assign(rows * dim_out, 0.0f);
        matrixMultAB(x, W.data(), output.data(), rows, dim_in, dim_out);
    }   

    vector<float> backward(const vector<float>& G) {
        matrixMultAtB(x_cache, G.data(), dW.data(), rows_cache, dim_in, dim_out);
        vector<float> dX(rows_cache * dim_in, 0.0f);
        matrixMultABt(G.data(), W.data(), dX.data(), rows_cache, dim_out, dim_in); // $$\boxed{\frac{\partial L}{\partial W} = X^{\top}G, \qquad \frac{\partial L}{\partial X} = G\,W^{\top}}$$
        return dX;
    }

    void zero_grad() {
        fill(dW.begin(), dW.end(), 0.0f);
    }
};

struct MultiHeadAttention {
    Linear Wq, Wk, Wv, Wo;
    vector<float> Q, K, V;
    vector<float> A;
    vector<float> O_concat;

    const float scalar = 1.0f / sqrtf((float)dim_head);
    RoPE rope;

    MultiHeadAttention() : Wq(dim_model, dim_model), Wk(dim_model, dim_model), Wv(dim_model, dim_model), Wo(dim_model, dim_model) {}

    void forward(const float* x, vector<float>& y, int rows) {
        Wq.forward(x, Q, rows);
        Wk.forward(x, K, rows);
        Wv.forward(x, V, rows);

        A.assign(num_heads * rows * rows, 0.0f);
        O_concat.assign(rows * dim_model, 0.0f);
        vector<float> S(rows * rows);

        for (int m = 0; m < num_heads; ++m) {
            int head_offset = m * dim_head; // split heads pos

            for (int i = 0; i < rows; ++i) {
                rope.forward(&Q[i * dim_model + head_offset], i);
                rope.forward(&K[i * dim_model + head_offset], i);
            }

            for (int i = 0; i < rows; ++i) {
                const float* q_im = &Q[i * dim_model + head_offset];
                float* s_i = &S[i * rows];

                for (int j = 0; j <= i; ++j) {
                    const float* k_jm = &K[j * dim_model + head_offset];
                    float dot = 0.0f;
                    for (int d = 0; d < dim_head; ++d)
                        dot += q_im[d] * k_jm[d];
                    s_i[j] = dot * scalar;
                }
                for (int j = i + 1; j < rows; ++j)
                    s_i[j] = -INFINITY; // causal mask
            }

            float* A_m = &A[m * rows * rows]; 
            for (int i = 0; i < rows; ++i) { // softmax
                const float* s_i = &S[i * rows];
                float* a_i = &A_m[i * rows];

                float max_val = s_i[0];
                for (int j = 1; j <= i; ++j)
                    if (s_i[j] > max_val) max_val = s_i[j];

                float sum_exp = 0.0f;
                for (int j = 0; j <= i; ++j) {
                    a_i[j] = expf(s_i[j] - max_val);
                    sum_exp += a_i[j];
                }
                float inv_sum = 1.0f / sum_exp;
                for (int j = 0; j <= i; ++j)
                    a_i[j] *= inv_sum;
            }

            for (int i = 0; i < rows; ++i) {
                const float* a_i = &A_m[i * rows];
                float* o_im = &O_concat[i * dim_model + head_offset];

                for (int j = 0; j <= i; ++j) {
                    float w = a_i[j];
                    const float* v_jm = &V[j * dim_model + head_offset];
                    for (int d = 0; d < dim_head; ++d)
                        o_im[d] += w * v_jm[d];
                }
            }
        }

        Wo.forward(O_concat.data(), y, rows);
    }

    vector<float> backward(const vector<float>& G, int rows) {
        vector<float> dO = Wo.backward(G); // $dO = G\,W_O^{\top} \in \mathbb{R}^{T \times d}$
        
        vector<float> dQ(rows * dim_model, 0.0f);
        vector<float> dK(rows * dim_model, 0.0f);
        vector<float> dV(rows * dim_model, 0.0f); // $dV_m = A_m^{\top} dO_m \in \mathbb{R}^{R \times d_h}$
        
        vector<float> dA(rows * rows, 0.0f);  // $dA_m = dO_m V_m^{\top} \in \mathbb{R}^{R \times R}$
        vector<float> dS(rows * rows, 0.0f);

        for (int m = 0; m < num_heads; ++m) {
            int head_offset  = m * dim_head;
            const float* A_m = &A[m * rows * rows];

            for (int i = 0; i < rows; ++i) { // $dV_m$
                const float* dO_i = &dO[i * dim_model + head_offset];
                const float* A_i = &A_m[i * rows];

                for (int j = 0; j <= i; ++j) {
                    float w = A_i[j];
                    float* dV_j = &dV[j * dim_model + head_offset];
                    for (int d = 0; d < dim_head; ++d)
                        dV_j[d] += w * dO_i[d];
                }
            }

            for (int i = 0; i < rows; ++i) { // $dA_m$
                const float* dO_i = &dO[i * dim_model + head_offset];
                float* dA_i = &dA[i * rows];

                for (int j = 0; j <= i; ++j) {
                    const float* v_j = &V[j * dim_model + head_offset];
                    float s = 0.0f;
                    for (int d = 0; d < dim_head; ++d)
                        s += dO_i[d] * v_j[d];
                    dA_i[j] = s;
                }
            }

            for (int i = 0; i < rows; ++i) { // $$dS_{m,\,ij} = \frac{1}{\sqrt{d_h}} \, A_{m,\,ij} \left( dA_{m,\,ij} - \sum_{k=0}^{i} dA_{m,\,ik}\,A_{m,\,ik} \right)$$
                const float* A_i = &A_m[i * rows];
                const float* dA_i = &dA[i * rows];
                float* dS_i = &dS[i * rows];

                float sum = 0.0f;
                for (int k = 0; k <= i; ++k)
                    sum += dA_i[k] * A_i[k];

                for (int j = 0; j <= i; ++j)
                    dS_i[j] = scalar * A_i[j] * (dA_i[j] - sum);
            }
            
            for (int i = 0; i < rows; ++i) {
                const float* dS_i = &dS[i * rows];
                const float* q_im = &Q[i * dim_model + head_offset];
                float* dq_im      = &dQ[i * dim_model + head_offset];

                for (int j = 0; j <= i; ++j) {
                    float ds          = dS_i[j];
                    const float* k_jm = &K[j * dim_model + head_offset];
                    float* dk_jm      = &dK[j * dim_model + head_offset];

                    for (int d = 0; d < dim_head; ++d) {
                        dq_im[d] += ds * k_jm[d]; // $$dQ'_m = dS_m K'_m \in \mathbb{R}^{T \times d_h}$$
                        dk_jm[d] += ds * q_im[d]; // $$dK'_m = dS_m^{\top} Q'_m \in \mathbb{R}^{T \times d_h}$$
                    }
                }
            }
            
            for (int i = 0; i < rows; ++i) {
                rope.backward(&dQ[i * dim_model + head_offset], i);
                rope.backward(&dK[i * dim_model + head_offset], i);
            }
        }

        // $$\boxed{\frac{\partial L}{\partial W_Q} = \hat{X}^{\top} dQ, \qquad \frac{\partial L}{\partial W_K} = \hat{X}^{\top} dK, \qquad \frac{\partial L}{\partial W_V} = \hat{X}^{\top} dV}$$
        
        
        // $$\boxed{\frac{\partial L}{\partial \hat{X}} = dQ\,W_Q^{\top} + dK\,W_K^{\top} + dV\,W_V^{\top} \in \mathbb{R}^{T \times d}}$$
        
        
        vector<float> dX_q = Wq.backward(dQ);
        vector<float> dX_k = Wk.backward(dK);
        vector<float> dX_v = Wv.backward(dV);

        vector<float> dX(rows * dim_model);
        for (size_t i = 0; i < dX.size(); ++i)
            dX[i] = dX_q[i] + dX_k[i] + dX_v[i];

        return dX;
    }

    void zero_grad() {
        Wq.zero_grad();
        Wk.zero_grad();
        Wv.zero_grad();
        Wo.zero_grad();
    }
};

struct SwiGLU {
    // Activation: SwiGLU > GeLU or ReLU
    // Feed Forward Network

    // $SwiGLU(x) = SiLU(xW_a) \odot (xW_b)$

    Linear gate;  // $W_a$
    Linear up;    // $W_b$
    Linear down;  // $W_c$

    vector<float> z, u;      // $[T \times d_{\text{ff}}]$
    vector<float> sig_z;     // $\sigma(Z) \in \mathbb{R}^{T \times d_{\text{ff}}}$ (cache para backward)
    vector<float> H;         // $H = S \odot U \in \mathbb{R}^{T \times d_{\text{ff}}}$ (producto Hadamard ($\odot$))

    SwiGLU() : gate(dim_model, dim_ff), up(dim_model, dim_ff), down(dim_ff, dim_model) {}

    void forward(const float* x, vector<float>& y, int rows) {
        // entrada $X \in \mathbb{R}^{T \times d}$ $\to$ Salida $Y \in \mathbb{R}^{T \times d}$
        sig_z.resize(rows * dim_ff);
        H.resize(rows * dim_ff);
        
        gate.forward(x, z, rows); // $Z = X\,W_a \in \mathbb{R}^{T \times d_{\text{ff}}}$
        up.forward(x, u, rows);   // $U = X\,W_b \in \mathbb{R}^{T \times d_{\text{ff}}}$

        for (int i = 0; i < rows * dim_ff; ++i) {
            sig_z[i] = 1.0f / (1.0f + expf(-z[i])); // $\sigma(z_{ij})$
            float silu = z[i] * sig_z[i];           // $S_{ij} = z_{ij} \cdot \sigma(z_{ij})$
            H[i] = silu * u[i];                     // $H_{ij} = S_{ij} \cdot U_{ij}$
        }

        down.forward(H.data(), y, rows); // $Y = H\,W_c \in \mathbb{R}^{T \times d}$
    }

    vector<float> backward(const vector<float>& G, int rows) {
        
        vector<float> dH = down.backward(G); // $\partial L/\partial H = G\,W_c^{\top}$

        vector<float> dZ(rows * dim_ff);
        vector<float> dU(rows * dim_ff);

        for (int i = 0; i < rows * dim_ff; ++i) {
            float silu_z = z[i] * sig_z[i];
            float d_silu = sig_z[i] + silu_z * (1.0f - sig_z[i]); // $\mathrm{SiLU}'(z)$

            dU[i] = dH[i] * silu_z;           // $\partial L/\partial U = \partial L/\partial H \odot S$
            dZ[i] = (dH[i] * u[i]) * d_silu;  // $\partial L/\partial Z = \left(\partial L/\partial H \odot U\right) \odot \mathrm{SiLU}'(Z)$
        }

        vector<float> dX_gate = gate.backward(dZ);
        vector<float> dX_up = up.backward(dU); // $\partial L/\partial X = \partial L/\partial Z \cdot W_a^{\top} + \partial L/\partial U \cdot W_b^{\top}$
        
        vector<float> dX(rows * dim_model);
        for (int i = 0; i < dX.size(); ++i) 
            dX[i] = dX_gate[i] + dX_up[i];

        return dX;
    }

    void zero_grad() {
        gate.zero_grad();
        up.zero_grad();
        down.zero_grad();
    }
};

struct TransformerBlock {
    RMSNormalization n1;
    MultiHeadAttention mha;
    RMSNormalization n2;
    SwiGLU swg;

    vector<float> norm1_out;
    vector<float> mha_out;
    vector<float> h_res;     // X + MHA(RMSNorm1(X))
    vector<float> norm2_out;
    vector<float> swg_out;

    TransformerBlock() {}

    void forward(const float* x, vector<float>& y, int rows) {      
        int total = rows * dim_model;
        h_res.resize(total);
        y.resize(total);

        n1.forward(x, norm1_out);
        mha.forward(norm1_out.data(), mha_out, rows);

        for (int i = 0; i < total; ++i)
            h_res[i] = x[i] + mha_out[i]; // H = X + MHA(n1(X))

        n2.forward(h_res.data(), norm2_out);
        swg.forward(norm2_out.data(), swg_out, rows);

        for (int i = 0; i < total; ++i)
            y[i] = h_res[i] + swg_out[i]; // Y = H + SwiGLU(n2(H))
    }

    vector<float> backward(const vector<float>& G, int rows) {
        int total = rows * dim_model;

        vector<float> dX_hat2 = swg.backward(G, rows);
        vector<float> dH_norm = n2.backward(dX_hat2.data());

        vector<float> dH(total);
        for (int i = 0; i < total; ++i)
            dH[i] = G[i] + dH_norm[i];

        vector<float> dX_hat1 = mha.backward(dH, rows);
        vector<float> dX_norm = n1.backward(dX_hat1.data());

        vector<float> dX(total);
        for (int i = 0; i < total; ++i)
            dX[i] = dH[i] + dX_norm[i];

        return dX;
    }

    void zero_grad() {
        n1.zero_grad();
        n2.zero_grad();
        mha.zero_grad();
        swg.zero_grad();
    }
};

struct GPT {
    TokenEmbedding emb;
    vector<TransformerBlock> blocks;
    RMSNormalization ln_f;
    Softmax sce; 

    vector<float> H_hat;

    GPT() : blocks(num_layers) {}

    float forward(const int* ids, const int* targets, int rows) {
        vector<float> H, H_sig;
        emb.forward(ids, H);

        for (auto& t : blocks) {
            t.forward(H.data(), H_sig, rows);
            H = move(H_sig);
        }
        ln_f.forward(H.data(), H_hat);

        vector<float> logits(seq_len * vocab_size, 0.0f);
        matrixMultABt(H_hat.data(), emb.E.data(), logits.data(), seq_len, dim_model, vocab_size); // logits = $\hat{H} · E^T$
        
        return sce.forward(logits.data(), targets);
    }

    void backward(const int* targets, float scale, int rows) {
        vector<float> D = sce.backward(targets, scale);

        vector<float> dH(seq_len * dim_model, 0.0f);
        matrixMultAB(D.data(), emb.E.data(), dH.data(), seq_len, vocab_size, dim_model); // $d\hat{H} = D \times E$
        matrixMultAtB(D.data(), H_hat.data(), emb.dE.data(), seq_len, vocab_size, dim_model);

        dH = ln_f.backward(dH.data());
        for (int l = (int)blocks.size() - 1; l >= 0; --l)
            dH = blocks[l].backward(dH, rows);
        emb.backward(dH.data()); // dE += O^T · dZ0
    }

    vector<pair<pair<vector<float>*, vector<float>*>, bool>> params() {
        vector<pair<pair<vector<float>*, vector<float>*>, bool>> p = {
            {{&emb.E, &emb.dE}, true},
            {{&ln_f.gamma, &ln_f.dgamma}, false}
        };
        for (auto& b : blocks) {
            p.push_back({{&b.mha.Wq.W, &b.mha.Wq.dW}, true});
            p.push_back({{&b.mha.Wk.W, &b.mha.Wk.dW}, true});
            p.push_back({{&b.mha.Wv.W, &b.mha.Wv.dW}, true});
            p.push_back({{&b.mha.Wo.W, &b.mha.Wo.dW}, true});
            p.push_back({{&b.swg.gate.W, &b.swg.gate.dW}, true});
            p.push_back({{&b.swg.up.W, &b.swg.up.dW}, true});
            p.push_back({{&b.swg.down.W, &b.swg.down.dW}, true});
            p.push_back({{&b.n1.gamma, &b.n1.dgamma}, false});
            p.push_back({{&b.n2.gamma, &b.n2.dgamma}, false});
        }
        return p;
    }

    void save(const string& path) {
        ofstream f(path, ios::binary);
        if (!f) { cerr << "Error al guardar " << path << "\n"; return; }
        auto P = params();
        for (auto& p : P) {
            const auto& w = *p.first.first;
            f.write(reinterpret_cast<const char*>(w.data()), w.size() * sizeof(float));
        }
    }

    bool load(const string& path) {
        ifstream f(path, ios::binary);
        if (!f) { cerr << "No se pudo abrir " << path << "\n"; return false; }
        auto P = params();
        for (auto& p : P) {
            auto& w = *p.first.first;
            f.read(reinterpret_cast<char*>(w.data()), w.size() * sizeof(float));
        }
        return true;
    }

    void zero_grad() {
        emb.zero_grad();
        ln_f.zero_grad();
        for (auto& t : blocks)
            t.zero_grad();
    }
};

struct AdamW {
    struct State {
        vector<float> mM, mV; // momentum media, momentum varianza
    };

    float beta1 = 0.9f, beta2 = 0.95f;
    float epsilon = 1e-8f;
    float weight_decay = 0.1f;

    int t = 0;
    double bc1 = 1.0, bc2 = 1.0;

    void beginStep() {
        t++;
        bc1 = 1.0 - pow((double)beta1, t);
        bc2 = 1.0 - pow((double)beta2, t);
    }

    void update(vector<float>& w, const vector<float>& dw, State& S, float lr, bool decay) { // lr = Learning Rate $\alpha$
        if (S.mM.empty()) { S.mM.assign(w.size(), 0.0f); S.mV.assign(w.size(), 0.0f); }

        for (size_t i = 0; i < w.size(); ++i) {
            float g = dw[i];
            S.mM[i] = beta1 * S.mM[i] + (1.0f - beta1) * g;     // $$m_t = \beta_1\, m_{t-1} + (1 - \beta_1)\, g_t$$
            S.mV[i] = beta2 * S.mV[i] + (1.0f - beta2) * g * g; // $$v_t = \beta_2\, v_{t-1} + (1 - \beta_2)\, g_t^{2}$$

            float mM_hat = (float)(S.mM[i] / bc1); // $$\hat{m}_t = \frac{m_t}{1 - \beta_1^{\,t}}$$ 

            float mV_hat = (float)(S.mV[i] / bc2); // $$\hat{v}_t = \frac{v_t}{1 - \beta_2^{\,t}}$$
 
            if (decay) w[i] *= (1.0f - lr * weight_decay); // weight decay $$\boxed{\theta_t = \theta_{t-1} - \alpha\,\frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}}$$
            w[i] -= lr * mM_hat / (sqrtf(mV_hat) + epsilon); 
        }
    }

    // cambio de Adam -> AdamW (gemini)
    float lr_schedule(int t, int t_warm, int t_max, float lr_max, float lr_min) {
        if (t < t_warm) 
            return lr_max * (float)(t + 1) / t_warm;

        float prog = (float)(t - t_warm) / (float)(t_max - t_warm);
        return lr_min + 0.5f * (lr_max - lr_min) * (1.0f + cosf(3.14159265f * prog));
    }

    float clip_grad_norm(vector<pair<pair<vector<float>*, vector<float>*>, bool>>& P, float c) {
        double sq = 0.0;
        for (auto& p : P) 
            for (float g : *p.first.second) 
                sq += (double)g * g;

        float norm = (float)sqrt(sq);
        if (norm > c) {
            float s = c / norm;
            for (auto& p : P)
                for (float& g : *p.first.second)
                    g *= s;
        }

        return norm; // imprimila: es un buen diagnóstico
    }
};