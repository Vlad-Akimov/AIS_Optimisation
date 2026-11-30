import java.util.SplittableRandom;

/**
 * Упрощённая искусственная иммунная сеть (п. 4.1.4 книги Карпенко) со сжатием по br.
 * Алгоритм и договорённости: spec/ALGORITHM.md.
 */
public final class Ais {

    public static final class Config {
        public int populationSize = 50;   // |S^b|
        public int nBest = 10;            // n_b
        public int nClones = 100;         // n_c
        public int nKeep = 5;             // n_d
        public double alpha = 0.04;       // коэффициент мутации
        public double br = 0.0;           // порог сжатия сети (0 - выключено)
        public int stagnationLimit = 20;  // delta_t
        public int maxIterations = 10_000;
        public long seed = 0;

        public Config copy() {
            Config c = new Config();
            c.populationSize = populationSize; c.nBest = nBest; c.nClones = nClones;
            c.nKeep = nKeep; c.alpha = alpha; c.br = br;
            c.stagnationLimit = stagnationLimit; c.maxIterations = maxIterations; c.seed = seed;
            return c;
        }

        void validate() {
            if (populationSize <= 0) throw new IllegalArgumentException("populationSize must be > 0");
            if (nBest <= 0 || nBest > populationSize) throw new IllegalArgumentException("nBest must be in (0, populationSize]");
            if (nClones <= 0) throw new IllegalArgumentException("nClones must be > 0");
            if (nKeep <= 0 || nKeep > nBest * nClones) throw new IllegalArgumentException("nKeep must be in (0, nBest*nClones]");
            if (alpha <= 0) throw new IllegalArgumentException("alpha must be > 0");
            if (br < 0) throw new IllegalArgumentException("br must be >= 0");
            if (stagnationLimit <= 0) throw new IllegalArgumentException("stagnationLimit must be > 0");
        }
    }

    public static final class Result {
        public double[] xBest;
        public double fBest;
        public int nIterations;     // выполненные итерации (включая delta_t итераций стагнации)
        public int tEnd;            // итерация последнего улучшения
        public long nEvaluations;   // n_f
        public double[] finalPop;   // populationSize * dim, отсортирована по возрастанию f
    }

    private final TestFunction f;
    private final Config c;
    private final SplittableRandom rng;
    private final int n;
    private long nEval = 0;

    public Ais(TestFunction f, Config cfg) {
        cfg.validate();
        this.f = f;
        this.c = cfg;
        this.rng = new SplittableRandom(cfg.seed);
        this.n = f.dim;
    }

    public Result optimize() {
        final int P = c.populationSize;
        double[] S = randomPoints(P);
        double[] fit = new double[P];
        for (int i = 0; i < P; i++) fit[i] = evalOne(S, i * n);

        double fBest = Double.POSITIVE_INFINITY;
        for (double v : fit) fBest = Math.min(fBest, v);
        int stagnation = 0, tLast = 0, nIter = 0;
        final int C = c.nBest * c.nClones;
        double[] clones = new double[C * n];
        double[] fitC = new double[C];

        for (int t = 1; t <= c.maxIterations; t++) {
            nIter = t;
            // 1-2. n_b лучших, клонирование n_c копий
            int[] order = sortedIdx(fit);
            // 3. мутация X += alpha * U(-0.5; 0.5) с обрезкой по границам
            for (int b = 0; b < c.nBest; b++) {
                int src = order[b] * n;
                for (int k = 0; k < c.nClones; k++) {
                    int dst = (b * c.nClones + k) * n;
                    for (int d = 0; d < n; d++) {
                        double v = S[src + d] + c.alpha * (rng.nextDouble() - 0.5);
                        clones[dst + d] = Math.min(Math.max(v, f.lo), f.hi);
                    }
                }
            }
            // 4. оценка клонов, оставляем n_d лучших
            for (int i = 0; i < C; i++) fitC[i] = evalOne(clones, i * n);
            int[] ordC = sortedIdx(fitC);

            // 5. S ∪ S^m -> (сжатие по br) -> |S^b| лучших
            final int total = P + c.nKeep;
            double[] allS = new double[total * n];
            double[] allF = new double[total];
            System.arraycopy(S, 0, allS, 0, P * n);
            System.arraycopy(fit, 0, allF, 0, P);
            for (int j = 0; j < c.nKeep; j++) {
                System.arraycopy(clones, ordC[j] * n, allS, (P + j) * n, n);
                allF[P + j] = fitC[ordC[j]];
            }
            int[] ord2 = sortedIdx(allF);

            int[] kept = new int[total];
            int nKept = 0;
            if (c.br <= 0) {
                for (int i = 0; i < P; i++) kept[nKept++] = ord2[i];
            } else {
                boolean[] keep = new boolean[total];
                java.util.Arrays.fill(keep, true);
                for (int i = 0; i < total; i++) {
                    if (!keep[i]) continue;
                    for (int j = i + 1; j < total; j++)
                        if (keep[j] && dist(allS, ord2[i] * n, allS, ord2[j] * n) <= c.br) keep[j] = false;
                }
                for (int i = 0; i < total && nKept < P; i++)
                    if (keep[i]) kept[nKept++] = ord2[i];
            }

            double[] newS = new double[P * n];
            double[] newF = new double[P];
            for (int i = 0; i < nKept; i++) {
                System.arraycopy(allS, kept[i] * n, newS, i * n, n);
                newF[i] = allF[kept[i]];
            }
            int deficit = P - nKept;
            if (deficit > 0) {  // дополняем случайными антителами
                double[] extra = randomPoints(deficit);
                for (int i = 0; i < deficit; i++) {
                    System.arraycopy(extra, i * n, newS, (nKept + i) * n, n);
                    newF[nKept + i] = evalOne(extra, i * n);
                }
                int[] o = sortedIdx(newF);
                double[] sS = new double[P * n];
                double[] sF = new double[P];
                for (int i = 0; i < P; i++) {
                    System.arraycopy(newS, o[i] * n, sS, i * n, n);
                    sF[i] = newF[o[i]];
                }
                newS = sS;
                newF = sF;
            }
            S = newS;
            fit = newF;

            if (fit[0] < fBest - 1e-12) { fBest = fit[0]; stagnation = 0; tLast = t; }
            else stagnation++;
            if (stagnation >= c.stagnationLimit) break;  // 6
        }

        Result r = new Result();
        r.xBest = java.util.Arrays.copyOf(S, n);
        r.fBest = fit[0];
        r.nIterations = nIter;
        r.tEnd = tLast;
        r.nEvaluations = nEval;
        r.finalPop = S;
        return r;
    }

    private double evalOne(double[] a, int off) {
        nEval++;
        return f.eval(a, off);
    }

    private double[] randomPoints(int count) {
        double[] out = new double[count * n];
        for (int i = 0; i < out.length; i++) out[i] = f.lo + (f.hi - f.lo) * rng.nextDouble();
        return out;
    }

    private double dist(double[] a, int oa, double[] b, int ob) {
        double s = 0.0;
        for (int i = 0; i < n; i++) { double d = a[oa + i] - b[ob + i]; s += d * d; }
        return Math.sqrt(s);
    }

    /** Индексы, упорядоченные по возрастанию значения; сортировка слиянием - устойчивая. */
    static int[] sortedIdx(double[] fit) {
        final int len = fit.length;
        int[] a = new int[len], b = new int[len];
        for (int i = 0; i < len; i++) a[i] = i;
        for (int w = 1; w < len; w <<= 1) {
            for (int lo = 0; lo < len; lo += 2 * w) {
                int mid = Math.min(lo + w, len), hi = Math.min(lo + 2 * w, len);
                int i = lo, j = mid, k = lo;
                while (i < mid && j < hi) b[k++] = (fit[a[j]] < fit[a[i]]) ? a[j++] : a[i++];
                while (i < mid) b[k++] = a[i++];
                while (j < hi) b[k++] = a[j++];
            }
            int[] tmp = a; a = b; b = tmp;
        }
        return a;
    }
}
