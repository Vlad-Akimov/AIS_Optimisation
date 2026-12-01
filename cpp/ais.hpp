// Упрощённая искусственная иммунная сеть (п. 4.1.4 книги Карпенко) со сжатием по br.
// Алгоритм и договорённости: spec/ALGORITHM.md.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

#include "functions.hpp"

namespace ais {

struct Config {
    int populationSize = 50;   // |S^b|
    int nBest = 10;            // n_b
    int nClones = 100;         // n_c
    int nKeep = 5;             // n_d
    double alpha = 0.04;       // коэффициент мутации
    double br = 0.0;           // порог сжатия сети (0 - выключено)
    int stagnationLimit = 20;  // delta_t
    int maxIterations = 10000;
    std::uint64_t seed = 0;

    void validate() const {
        if (populationSize <= 0) throw std::invalid_argument("populationSize must be > 0");
        if (nBest <= 0 || nBest > populationSize) throw std::invalid_argument("nBest must be in (0, populationSize]");
        if (nClones <= 0) throw std::invalid_argument("nClones must be > 0");
        if (nKeep <= 0 || nKeep > nBest * nClones) throw std::invalid_argument("nKeep must be in (0, nBest*nClones]");
        if (alpha <= 0) throw std::invalid_argument("alpha must be > 0");
        if (br < 0) throw std::invalid_argument("br must be >= 0");
        if (stagnationLimit <= 0) throw std::invalid_argument("stagnationLimit must be > 0");
    }
};

struct Result {
    std::vector<double> xBest;
    double fBest = 0;
    int nIterations = 0;            // выполненные итерации (включая delta_t итераций стагнации)
    int tEnd = 0;                   // итерация последнего улучшения
    long long nEvaluations = 0;     // n_f
    std::vector<double> finalPop;   // populationSize * dim, отсортирована по возрастанию f
};

// Генератор: mt19937_64, double в [0; 1) из старших 53 бит (не зависит от реализации stdlib).
class Rng {
public:
    explicit Rng(std::uint64_t seed) : g_(seed) {}
    double next() { return static_cast<double>(g_() >> 11) * (1.0 / 9007199254740992.0); }
private:
    std::mt19937_64 g_;
};

class ImmuneNetwork {
public:
    ImmuneNetwork(const TestFunction& f, const Config& cfg)
        : f_(f), c_(cfg), rng_(cfg.seed), n_(f.dim) { c_.validate(); }

    Result optimize() {
        const int n = n_, P = c_.populationSize;
        std::vector<double> S;
        randomPoints(P, S);
        std::vector<double> fit(P);
        for (int i = 0; i < P; ++i) fit[i] = evalOne(&S[(size_t)i * n]);

        double fBest = *std::min_element(fit.begin(), fit.end());
        int stagnation = 0, tLast = 0, nIter = 0;
        const int C = c_.nBest * c_.nClones;
        std::vector<double> clones((size_t)C * n), fitC(C);

        for (int t = 1; t <= c_.maxIterations; ++t) {
            nIter = t;
            // 1-2. n_b лучших, клонирование n_c копий
            std::vector<int> order = sortedIdx(fit);
            // 3. мутация X += alpha * U(-0.5; 0.5) с обрезкой по границам
            for (int b = 0; b < c_.nBest; ++b) {
                const double* src = &S[(size_t)order[b] * n];
                for (int c = 0; c < c_.nClones; ++c) {
                    double* dst = &clones[((size_t)b * c_.nClones + c) * n];
                    for (int k = 0; k < n; ++k) {
                        double v = src[k] + c_.alpha * (rng_.next() - 0.5);
                        dst[k] = std::min(std::max(v, f_.lo), f_.hi);
                    }
                }
            }
            // 4. оценка клонов, оставляем n_d лучших
            for (int i = 0; i < C; ++i) fitC[i] = evalOne(&clones[(size_t)i * n]);
            std::vector<int> ordC = sortedIdx(fitC);

            // 5. S ∪ S^m -> (сжатие по br) -> |S^b| лучших
            const int total = P + c_.nKeep;
            std::vector<double> allS((size_t)total * n), allF(total);
            std::copy(S.begin(), S.end(), allS.begin());
            std::copy(fit.begin(), fit.end(), allF.begin());
            for (int j = 0; j < c_.nKeep; ++j) {
                std::copy(&clones[(size_t)ordC[j] * n], &clones[(size_t)ordC[j] * n] + n,
                          &allS[(size_t)(P + j) * n]);
                allF[P + j] = fitC[ordC[j]];
            }
            std::vector<int> ord2 = sortedIdx(allF);

            std::vector<int> kept;  // индексы в allS в порядке возрастания f
            if (c_.br <= 0) {
                kept.assign(ord2.begin(), ord2.begin() + P);
            } else {
                std::vector<char> keep(total, 1);
                for (int i = 0; i < total; ++i) {
                    if (!keep[i]) continue;
                    for (int j = i + 1; j < total; ++j)
                        if (keep[j] && dist(&allS[(size_t)ord2[i] * n], &allS[(size_t)ord2[j] * n]) <= c_.br)
                            keep[j] = 0;
                }
                for (int i = 0; i < total && (int)kept.size() < P; ++i)
                    if (keep[i]) kept.push_back(ord2[i]);
            }

            std::vector<double> newS;
            std::vector<double> newF;
            newS.reserve((size_t)P * n);
            for (int idx : kept) {
                newS.insert(newS.end(), &allS[(size_t)idx * n], &allS[(size_t)idx * n] + n);
                newF.push_back(allF[idx]);
            }
            const int deficit = P - (int)kept.size();
            if (deficit > 0) {  // дополняем случайными антителами
                std::vector<double> extra;
                randomPoints(deficit, extra);
                for (int i = 0; i < deficit; ++i) {
                    newF.push_back(evalOne(&extra[(size_t)i * n]));
                    newS.insert(newS.end(), &extra[(size_t)i * n], &extra[(size_t)i * n] + n);
                }
                std::vector<int> o = sortedIdx(newF);
                std::vector<double> sS((size_t)P * n), sF(P);
                for (int i = 0; i < P; ++i) {
                    std::copy(&newS[(size_t)o[i] * n], &newS[(size_t)o[i] * n] + n, &sS[(size_t)i * n]);
                    sF[i] = newF[o[i]];
                }
                newS.swap(sS);
                newF.swap(sF);
            }
            S.swap(newS);
            fit.swap(newF);

            if (fit[0] < fBest - 1e-12) { fBest = fit[0]; stagnation = 0; tLast = t; }
            else ++stagnation;
            if (stagnation >= c_.stagnationLimit) break;  // 6
        }

        Result r;
        r.xBest.assign(S.begin(), S.begin() + n);
        r.fBest = fit[0];
        r.nIterations = nIter;
        r.tEnd = tLast;
        r.nEvaluations = nEval_;
        r.finalPop = S;
        return r;
    }

private:
    const TestFunction& f_;
    Config c_;
    Rng rng_;
    int n_;
    long long nEval_ = 0;

    double evalOne(const double* x) { ++nEval_; return f_(x); }

    void randomPoints(int count, std::vector<double>& out) {
        out.resize((size_t)count * n_);
        for (auto& v : out) v = f_.lo + (f_.hi - f_.lo) * rng_.next();
    }

    double dist(const double* a, const double* b) const {
        double s = 0.0;
        for (int i = 0; i < n_; ++i) { double d = a[i] - b[i]; s += d * d; }
        return std::sqrt(s);
    }

    // Индексы, упорядоченные по возрастанию значения; сортировка устойчивая.
    static std::vector<int> sortedIdx(const std::vector<double>& fit) {
        std::vector<int> idx(fit.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return fit[a] < fit[b]; });
        return idx;
    }
};

}  // namespace ais
