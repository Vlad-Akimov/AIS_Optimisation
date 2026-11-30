// Тестовые функции (spec/functions.md). Все функции - для минимизации.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace ais {

constexpr double PI = 3.14159265358979323846;

enum class FuncId { Sphere, Rosenbrock, Rastrigin, Ackley, Griewank, Levy, Schwefel, Step, Himmelblau };

struct TestFunction {
    std::string name;
    FuncId id{};
    int dim = 0;
    double lo = 0, hi = 0;          // одинаковые границы для всех координат
    bool supportsShift = true;
    bool xMetricValid = true;       // false: расстояние до оптимума не определено (Step)
    std::vector<double> shift;      // x0_i = 0.4*hi*sin(i+1) или нули
    std::vector<std::vector<double>> optima;  // все известные минимумы (с учётом сдвига)

    static std::vector<std::string> names() {
        return {"sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
                "levy", "schwefel", "step", "himmelblau"};
    }

    // Бросает std::invalid_argument, если размерность не поддерживается или имя неизвестно.
    static TestFunction create(const std::string& rawName, int dim, bool shifted) {
        std::string nm = rawName;
        std::transform(nm.begin(), nm.end(), nm.begin(),
                       [](unsigned char c) { return (char)std::tolower(c); });
        TestFunction f;
        f.name = nm;
        f.dim = dim;
        int minDim = 1, fixedDim = 0;
        if (nm == "sphere")          { f.id = FuncId::Sphere;     f.lo = -5.12;  f.hi = 5.12; }
        else if (nm == "rosenbrock") { f.id = FuncId::Rosenbrock; f.lo = -2.048; f.hi = 2.048; minDim = 2; }
        else if (nm == "rastrigin")  { f.id = FuncId::Rastrigin;  f.lo = -5.12;  f.hi = 5.12; }
        else if (nm == "ackley")     { f.id = FuncId::Ackley;     f.lo = -5.12;  f.hi = 5.12; }
        else if (nm == "griewank")   { f.id = FuncId::Griewank;   f.lo = -10.0;  f.hi = 10.0; }
        else if (nm == "levy")       { f.id = FuncId::Levy;       f.lo = -10.0;  f.hi = 10.0; }
        else if (nm == "schwefel")   { f.id = FuncId::Schwefel;   f.lo = -5.12;  f.hi = 5.12; }
        else if (nm == "step")       { f.id = FuncId::Step;       f.lo = -5.12;  f.hi = 5.12;
                                       f.supportsShift = false; f.xMetricValid = false; }
        else if (nm == "himmelblau") { f.id = FuncId::Himmelblau; f.lo = -6.0;   f.hi = 6.0;
                                       f.supportsShift = false; fixedDim = 2; }
        else throw std::invalid_argument("unknown function: " + rawName);

        if (fixedDim != 0 && dim != fixedDim)
            throw std::invalid_argument(nm + ": dim must be " + std::to_string(fixedDim));
        if (dim < minDim)
            throw std::invalid_argument(nm + ": dim must be >= " + std::to_string(minDim));
        if (shifted && !f.supportsShift)
            throw std::invalid_argument(nm + ": shift is not supported");

        f.shift.assign(dim, 0.0);
        if (shifted)
            for (int i = 0; i < dim; ++i) f.shift[i] = 0.4 * f.hi * std::sin(i + 1.0);

        switch (f.id) {
            case FuncId::Rosenbrock:
            case FuncId::Levy:
                f.optima.push_back(std::vector<double>(dim, 1.0));
                break;
            case FuncId::Step:
                f.optima.push_back(std::vector<double>(dim, -5.06));
                break;
            case FuncId::Himmelblau:
                f.optima = {{3.0, 2.0}, {-2.805118, 3.131312},
                            {3.584428, -1.848126}, {-3.779310, -3.283186}};
                break;
            default:
                f.optima.push_back(std::vector<double>(dim, 0.0));
        }
        for (auto& o : f.optima)
            for (int i = 0; i < dim; ++i) o[i] += f.shift[i];
        return f;
    }

    // Значение функции в точке x (длины dim) в исходных координатах.
    double operator()(const double* x) const {
        const int n = dim;
        auto z = [&](int i) { return x[i] - shift[i]; };
        double s = 0.0;
        switch (id) {
            case FuncId::Sphere:
                for (int i = 0; i < n; ++i) { double v = z(i); s += v * v; }
                return s;
            case FuncId::Rosenbrock:
                for (int i = 0; i + 1 < n; ++i) {
                    double a = z(i), b = z(i + 1);
                    s += 100.0 * (b - a * a) * (b - a * a) + (1.0 - a) * (1.0 - a);
                }
                return s;
            case FuncId::Rastrigin:
                for (int i = 0; i < n; ++i) {
                    double v = z(i);
                    s += v * v - 10.0 * std::cos(2.0 * PI * v) + 10.0;
                }
                return s;
            case FuncId::Ackley: {
                double sq = 0.0, cs = 0.0;
                for (int i = 0; i < n; ++i) { double v = z(i); sq += v * v; cs += std::cos(2.0 * PI * v); }
                return -20.0 * std::exp(-0.2 * std::sqrt(sq / n)) - std::exp(cs / n)
                       + 20.0 + std::exp(1.0);
            }
            case FuncId::Griewank: {
                double sq = 0.0, pr = 1.0;
                for (int i = 0; i < n; ++i) {
                    double v = z(i);
                    sq += v * v;
                    pr *= std::cos(v / std::sqrt(i + 1.0));
                }
                return sq / 4000.0 - pr + 1.0;
            }
            case FuncId::Levy: {
                auto w = [&](int i) { return 1.0 + (z(i) - 1.0) / 4.0; };
                double s1 = std::sin(PI * w(0));
                double r = s1 * s1;
                for (int i = 0; i + 1 < n; ++i) {
                    double wi = w(i), sn = std::sin(PI * wi + 1.0);
                    r += (wi - 1.0) * (wi - 1.0) * (1.0 + 10.0 * sn * sn);
                }
                double wl = w(n - 1), s2 = std::sin(2.0 * PI * wl);
                r += (wl - 1.0) * (wl - 1.0) * (1.0 + s2 * s2);
                return r;
            }
            case FuncId::Schwefel:
                for (int i = 0; i < n; ++i) s = std::max(s, std::fabs(z(i)));
                return s;
            case FuncId::Step:
                for (int i = 0; i < n; ++i) s += std::floor(z(i)) + 6.0;
                return s;
            case FuncId::Himmelblau: {
                double x1 = z(0), x2 = z(1);
                double a = x1 * x1 + x2 - 11.0, b = x1 + x2 * x2 - 7.0;
                return a * a + b * b;
            }
        }
        return 0.0;
    }
};

}  // namespace ais
