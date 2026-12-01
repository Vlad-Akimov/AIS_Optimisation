// Мультистарт-бенчмарк и проверка контрольных значений (golden).
//
//   ais_bench --funcs rosenbrock,rastrigin --dims 2,10 --runs 30 --n_c 100 --alpha 0.04 --br 0 --out runs.csv
//   ais_bench --funcs all --shifted 1
//   ais_bench --golden ../tests/golden/golden.csv
//
// Формат вывода (по строке на старт): см. kHeader. Схема общая для Python, C++ и Java.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "ais.hpp"
#include "functions.hpp"

using namespace ais;

static const char* kLang = "cpp";
static const char* kHeader =
    "lang,func,dim,shifted,n_c,alpha,br,run,seed,f_best,n_iterations,t_end,"
    "n_evaluations,time_s,dist_opt,optima_found,n_optima";
static const double kTolX = 0.05;  // радиус для подсчёта найденных оптимумов

static std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::string cur;
    std::stringstream ss(s);
    while (std::getline(ss, cur, sep)) if (!cur.empty()) out.push_back(cur);
    return out;
}

static std::string num(double v) {
    if (std::isnan(v)) return "nan";
    char buf[40];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    return buf;
}

static double distance(const double* a, const double* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) { double d = a[i] - b[i]; s += d * d; }
    return std::sqrt(s);
}

// ---------- проверка golden ----------
static int checkGolden(const std::string& path) {
    std::ifstream in(path);
    if (!in) { std::cerr << "cannot open " << path << "\n"; return 2; }
    std::string line;
    std::getline(in, line);  // заголовок
    int total = 0, bad = 0;
    double worst = 0.0;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        auto cols = split(line, ',');
        if (cols.size() != 5) { std::cerr << "bad line: " << line << "\n"; return 2; }
        TestFunction f = TestFunction::create(cols[0], std::stoi(cols[1]), std::stoi(cols[2]) != 0);
        std::vector<double> x;
        for (auto& t : split(cols[3], ';')) x.push_back(std::strtod(t.c_str(), nullptr));
        double expected = std::strtod(cols[4].c_str(), nullptr);
        double got = f(x.data());
        double tol = 1e-9 * std::max(1.0, std::fabs(expected));
        double err = std::fabs(got - expected);
        worst = std::max(worst, err / std::max(1.0, std::fabs(expected)));
        ++total;
        if (!(err <= tol)) {
            if (bad++ < 5) std::cerr << "MISMATCH " << line << " got=" << num(got) << "\n";
        }
    }
    std::cout << "golden: " << total << " rows, " << bad << " mismatches, max rel err "
              << worst << "\n";
    return bad == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    std::map<std::string, std::string> opt = {
        {"funcs", "rosenbrock"}, {"dims", "2"}, {"runs", "30"}, {"n_c", "100"},
        {"alpha", "0.04"}, {"br", "0"}, {"shifted", "0"}, {"seed_base", "0"},
        {"warmup", "0"}, {"out", ""}, {"golden", ""}};
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k.rfind("--", 0) != 0 || !opt.count(k.substr(2))) {
            std::cerr << "unknown option " << k << "\n";
            return 2;
        }
        opt[k.substr(2)] = argv[i + 1];
    }

    try {
        if (!opt["golden"].empty()) return checkGolden(opt["golden"]);

        std::vector<std::string> funcs = opt["funcs"] == "all" ? TestFunction::names() : split(opt["funcs"], ',');
        std::vector<int> dims;
        for (auto& d : split(opt["dims"], ',')) dims.push_back(std::stoi(d));
        const int runs = std::stoi(opt["runs"]), warmup = std::stoi(opt["warmup"]);
        const long long seedBase = std::stoll(opt["seed_base"]);
        const bool wantShift = std::stoi(opt["shifted"]) != 0;

        Config base;
        base.nClones = std::stoi(opt["n_c"]);
        base.alpha = std::stod(opt["alpha"]);
        base.br = std::stod(opt["br"]);

        std::ofstream file;
        if (!opt["out"].empty()) file.open(opt["out"]);
        std::ostream& out = opt["out"].empty() ? std::cout : file;
        out << kHeader << "\n";

        for (const auto& fname : funcs) {
            for (int dim : dims) {
                TestFunction f;
                try {
                    TestFunction probe = TestFunction::create(fname, dim, false);
                    f = TestFunction::create(fname, dim, wantShift && probe.supportsShift);
                } catch (const std::invalid_argument&) {
                    continue;  // размерность не поддерживается
                }
                const bool shifted = f.shift.size() && wantShift && f.supportsShift;

                for (int w = 0; w < warmup; ++w) {  // прогрев (не измеряется)
                    Config c = base; c.seed = 1000000 + w;
                    ImmuneNetwork(f, c).optimize();
                }
                for (int r = 0; r < runs; ++r) {
                    Config c = base;
                    c.seed = static_cast<std::uint64_t>(seedBase + r);
                    ImmuneNetwork net(f, c);
                    auto t0 = std::chrono::steady_clock::now();
                    Result res = net.optimize();
                    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

                    double distOpt = NAN;
                    int found = -1;
                    if (f.xMetricValid) {
                        distOpt = 1e300;
                        for (auto& o : f.optima) distOpt = std::min(distOpt, distance(res.xBest.data(), o.data(), dim));
                        found = 0;
                        const int P = (int)(res.finalPop.size() / dim);
                        for (auto& o : f.optima) {
                            double m = 1e300;
                            for (int i = 0; i < P; ++i) m = std::min(m, distance(&res.finalPop[(size_t)i * dim], o.data(), dim));
                            if (m <= kTolX) ++found;
                        }
                    }
                    out << kLang << ',' << f.name << ',' << dim << ',' << (shifted ? 1 : 0) << ','
                        << c.nClones << ',' << num(c.alpha) << ',' << num(c.br) << ',' << r << ',' << c.seed << ','
                        << num(res.fBest) << ',' << res.nIterations << ',' << res.tEnd << ','
                        << res.nEvaluations << ',' << num(sec) << ',' << num(distOpt) << ','
                        << found << ',' << f.optima.size() << "\n";
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
