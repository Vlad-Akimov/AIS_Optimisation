import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Мультистарт-бенчмарк и проверка контрольных значений (golden).
 *
 *   java -cp out Bench --funcs rosenbrock,rastrigin --dims 2,10 --runs 30 --out runs.csv
 *   java -cp out Bench --golden ../tests/golden/golden.csv
 *
 * Формат вывода (по строке на старт): см. HEADER. Схема общая для Python, C++ и Java.
 */
public final class Bench {
    private static final String LANG = "java";
    private static final String HEADER =
            "lang,func,dim,shifted,n_c,alpha,br,run,seed,f_best,n_iterations,t_end,"
          + "n_evaluations,time_s,dist_opt,optima_found,n_optima";
    private static final double TOL_X = 0.05;  // радиус для подсчёта найденных оптимумов

    private static List<String> split(String s, char sep) {
        List<String> out = new ArrayList<>();
        for (String p : s.split(String.valueOf(sep))) if (!p.isEmpty()) out.add(p);
        return out;
    }

    private static String num(double v) {
        return Double.isNaN(v) ? "nan" : Double.toString(v);
    }

    private static double distance(double[] a, int oa, double[] b) {
        double s = 0.0;
        for (int i = 0; i < b.length; i++) { double d = a[oa + i] - b[i]; s += d * d; }
        return Math.sqrt(s);
    }

    private static int checkGolden(String path) throws IOException {
        int total = 0, bad = 0;
        double worst = 0.0;
        try (BufferedReader in = Files.newBufferedReader(Paths.get(path), StandardCharsets.UTF_8)) {
            String line = in.readLine();  // заголовок
            while ((line = in.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;
                String[] cols = line.split(",");
                if (cols.length != 5) { System.err.println("bad line: " + line); return 2; }
                TestFunction f = TestFunction.create(cols[0], Integer.parseInt(cols[1]),
                        Integer.parseInt(cols[2]) != 0);
                String[] xs = cols[3].split(";");
                double[] x = new double[xs.length];
                for (int i = 0; i < xs.length; i++) x[i] = Double.parseDouble(xs[i]);
                double expected = Double.parseDouble(cols[4]);
                double got = f.eval(x);
                double err = Math.abs(got - expected);
                double scale = Math.max(1.0, Math.abs(expected));
                worst = Math.max(worst, err / scale);
                total++;
                if (!(err <= 1e-9 * scale)) {
                    if (bad++ < 5) System.err.println("MISMATCH " + line + " got=" + num(got));
                }
            }
        }
        System.out.println("golden: " + total + " rows, " + bad + " mismatches, max rel err " + worst);
        return bad == 0 ? 0 : 1;
    }

    public static void main(String[] args) throws IOException {
        Map<String, String> opt = new HashMap<>();
        opt.put("funcs", "rosenbrock"); opt.put("dims", "2"); opt.put("runs", "30");
        opt.put("n_c", "100"); opt.put("alpha", "0.04"); opt.put("br", "0");
        opt.put("shifted", "0"); opt.put("seed_base", "0"); opt.put("warmup", "0");
        opt.put("out", ""); opt.put("golden", "");
        for (int i = 0; i + 1 < args.length; i += 2) {
            String k = args[i];
            if (!k.startsWith("--") || !opt.containsKey(k.substring(2))) {
                System.err.println("unknown option " + k);
                System.exit(2);
            }
            opt.put(k.substring(2), args[i + 1]);
        }

        try {
            if (!opt.get("golden").isEmpty()) System.exit(checkGolden(opt.get("golden")));

            List<String> funcs = opt.get("funcs").equals("all") ? TestFunction.names() : split(opt.get("funcs"), ',');
            List<Integer> dims = new ArrayList<>();
            for (String d : split(opt.get("dims"), ',')) dims.add(Integer.parseInt(d));
            final int runs = Integer.parseInt(opt.get("runs")), warmup = Integer.parseInt(opt.get("warmup"));
            final long seedBase = Long.parseLong(opt.get("seed_base"));
            final boolean wantShift = Integer.parseInt(opt.get("shifted")) != 0;

            Ais.Config base = new Ais.Config();
            base.nClones = Integer.parseInt(opt.get("n_c"));
            base.alpha = Double.parseDouble(opt.get("alpha"));
            base.br = Double.parseDouble(opt.get("br"));

            PrintStream out = opt.get("out").isEmpty()
                    ? System.out
                    : new PrintStream(Files.newOutputStream(Paths.get(opt.get("out"))), false, "UTF-8");
            out.println(HEADER);

            for (String fname : funcs) {
                for (int dim : dims) {
                    TestFunction f;
                    boolean shifted;
                    try {
                        TestFunction probe = TestFunction.create(fname, dim, false);
                        shifted = wantShift && probe.supportsShift;
                        f = TestFunction.create(fname, dim, shifted);
                    } catch (IllegalArgumentException e) {
                        continue;  // размерность не поддерживается
                    }

                    for (int w = 0; w < warmup; w++) {  // прогрев JIT (не измеряется)
                        Ais.Config c = base.copy();
                        c.seed = 1_000_000L + w;
                        new Ais(f, c).optimize();
                    }
                    for (int r = 0; r < runs; r++) {
                        Ais.Config c = base.copy();
                        c.seed = seedBase + r;
                        Ais net = new Ais(f, c);
                        long t0 = System.nanoTime();
                        Ais.Result res = net.optimize();
                        double sec = (System.nanoTime() - t0) * 1e-9;

                        double distOpt = Double.NaN;
                        int found = -1;
                        if (f.xMetricValid) {
                            distOpt = Double.MAX_VALUE;
                            for (double[] o : f.optima) distOpt = Math.min(distOpt, distance(res.xBest, 0, o));
                            found = 0;
                            int P = res.finalPop.length / dim;
                            for (double[] o : f.optima) {
                                double m = Double.MAX_VALUE;
                                for (int i = 0; i < P; i++) m = Math.min(m, distance(res.finalPop, i * dim, o));
                                if (m <= TOL_X) found++;
                            }
                        }
                        out.println(LANG + "," + f.name + "," + dim + "," + (shifted ? 1 : 0) + ","
                                + c.nClones + "," + num(c.alpha) + "," + num(c.br) + "," + r + "," + c.seed + ","
                                + num(res.fBest) + "," + res.nIterations + "," + res.tEnd + ","
                                + res.nEvaluations + "," + num(sec) + "," + num(distOpt) + ","
                                + found + "," + f.optima.size());
                    }
                }
            }
            out.flush();
            if (out != System.out) out.close();
        } catch (RuntimeException e) {
            System.err.println("error: " + e.getMessage());
            System.exit(1);
        }
    }
}
