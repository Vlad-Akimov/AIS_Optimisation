import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/** Тестовые функции (spec/functions.md). Все функции - для минимизации. */
public final class TestFunction {
    public final String name;
    public final int dim;
    public final double lo, hi;            // одинаковые границы для всех координат
    public final boolean supportsShift;
    public final boolean xMetricValid;     // false: расстояние до оптимума не определено (Step)
    public final double[] shift;           // x0_i = 0.4*hi*sin(i+1) или нули
    public final List<double[]> optima;    // все известные минимумы (с учётом сдвига)
    private final String id;
    private final int code;   // индекс в names(): быстрый switch вместо сравнения строк

    private TestFunction(String id, int dim, double lo, double hi, boolean supportsShift,
                         boolean xMetricValid, boolean shifted, List<double[]> zOptima) {
        this.id = id;
        this.code = names().indexOf(id);
        this.name = id;
        this.dim = dim;
        this.lo = lo;
        this.hi = hi;
        this.supportsShift = supportsShift;
        this.xMetricValid = xMetricValid;
        this.shift = new double[dim];
        if (shifted) {
            for (int i = 0; i < dim; i++) shift[i] = 0.4 * hi * Math.sin(i + 1.0);
        }
        this.optima = new ArrayList<>();
        for (double[] z : zOptima) {
            double[] x = new double[dim];
            for (int i = 0; i < dim; i++) x[i] = z[i] + shift[i];
            optima.add(x);
        }
    }

    public static List<String> names() {
        return List.of("sphere", "rosenbrock", "rastrigin", "ackley", "griewank",
                "levy", "schwefel", "step", "himmelblau");
    }

    /** Бросает IllegalArgumentException, если имя неизвестно или размерность/сдвиг не поддерживаются. */
    public static TestFunction create(String rawName, int dim, boolean shifted) {
        String nm = rawName.toLowerCase(Locale.ROOT);
        double lo, hi;
        int minDim = 1, fixedDim = 0;
        boolean supportsShift = true, xValid = true;
        switch (nm) {
            case "sphere":     lo = -5.12;  hi = 5.12;  break;
            case "rosenbrock": lo = -2.048; hi = 2.048; minDim = 2; break;
            case "rastrigin":  lo = -5.12;  hi = 5.12;  break;
            case "ackley":     lo = -5.12;  hi = 5.12;  break;
            case "griewank":   lo = -10.0;  hi = 10.0;  break;
            case "levy":       lo = -10.0;  hi = 10.0;  break;
            case "schwefel":   lo = -5.12;  hi = 5.12;  break;
            case "step":       lo = -5.12;  hi = 5.12;  supportsShift = false; xValid = false; break;
            case "himmelblau": lo = -6.0;   hi = 6.0;   supportsShift = false; fixedDim = 2; break;
            default: throw new IllegalArgumentException("unknown function: " + rawName);
        }
        if (fixedDim != 0 && dim != fixedDim)
            throw new IllegalArgumentException(nm + ": dim must be " + fixedDim);
        if (dim < minDim)
            throw new IllegalArgumentException(nm + ": dim must be >= " + minDim);
        if (shifted && !supportsShift)
            throw new IllegalArgumentException(nm + ": shift is not supported");

        List<double[]> z = new ArrayList<>();
        switch (nm) {
            case "rosenbrock":
            case "levy":
                z.add(filled(dim, 1.0));
                break;
            case "step":
                z.add(filled(dim, -5.06));
                break;
            case "himmelblau":
                z.add(new double[]{3.0, 2.0});
                z.add(new double[]{-2.805118, 3.131312});
                z.add(new double[]{3.584428, -1.848126});
                z.add(new double[]{-3.779310, -3.283186});
                break;
            default:
                z.add(filled(dim, 0.0));
        }
        return new TestFunction(nm, dim, lo, hi, supportsShift, xValid, shifted, z);
    }

    private static double[] filled(int n, double v) {
        double[] a = new double[n];
        java.util.Arrays.fill(a, v);
        return a;
    }

    /** Значение функции в точке x (длины dim) в исходных координатах. */
    public double eval(double[] x, int off) {
        final int n = dim;
        double s = 0.0;
        switch (code) {
            case 0:
                for (int i = 0; i < n; i++) { double v = x[off + i] - shift[i]; s += v * v; }
                return s;
            case 1:
                for (int i = 0; i + 1 < n; i++) {
                    double a = x[off + i] - shift[i], b = x[off + i + 1] - shift[i + 1];
                    s += 100.0 * (b - a * a) * (b - a * a) + (1.0 - a) * (1.0 - a);
                }
                return s;
            case 2:
                for (int i = 0; i < n; i++) {
                    double v = x[off + i] - shift[i];
                    s += v * v - 10.0 * Math.cos(2.0 * Math.PI * v) + 10.0;
                }
                return s;
            case 3: {
                double sq = 0.0, cs = 0.0;
                for (int i = 0; i < n; i++) {
                    double v = x[off + i] - shift[i];
                    sq += v * v;
                    cs += Math.cos(2.0 * Math.PI * v);
                }
                return -20.0 * Math.exp(-0.2 * Math.sqrt(sq / n)) - Math.exp(cs / n) + 20.0 + Math.E;
            }
            case 4: {
                double sq = 0.0, pr = 1.0;
                for (int i = 0; i < n; i++) {
                    double v = x[off + i] - shift[i];
                    sq += v * v;
                    pr *= Math.cos(v / Math.sqrt(i + 1.0));
                }
                return sq / 4000.0 - pr + 1.0;
            }
            case 5: {
                double w0 = 1.0 + (x[off] - shift[0] - 1.0) / 4.0;
                double s1 = Math.sin(Math.PI * w0);
                double r = s1 * s1;
                for (int i = 0; i + 1 < n; i++) {
                    double wi = 1.0 + (x[off + i] - shift[i] - 1.0) / 4.0;
                    double sn = Math.sin(Math.PI * wi + 1.0);
                    r += (wi - 1.0) * (wi - 1.0) * (1.0 + 10.0 * sn * sn);
                }
                double wl = 1.0 + (x[off + n - 1] - shift[n - 1] - 1.0) / 4.0;
                double s2 = Math.sin(2.0 * Math.PI * wl);
                r += (wl - 1.0) * (wl - 1.0) * (1.0 + s2 * s2);
                return r;
            }
            case 6:
                for (int i = 0; i < n; i++) s = Math.max(s, Math.abs(x[off + i] - shift[i]));
                return s;
            case 7:
                for (int i = 0; i < n; i++) s += Math.floor(x[off + i] - shift[i]) + 6.0;
                return s;
            case 8: {
                double x1 = x[off] - shift[0], x2 = x[off + 1] - shift[1];
                double a = x1 * x1 + x2 - 11.0, b = x1 + x2 * x2 - 7.0;
                return a * a + b * b;
            }
            default:
                throw new IllegalStateException(id);
        }
    }

    public double eval(double[] x) { return eval(x, 0); }
}
