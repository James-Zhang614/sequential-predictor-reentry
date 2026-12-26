// engine.c -- revision 6.  Rolling Lasso with real-time entry, outcomes with a known conditional mean, and Monte Carlo for the
// gate and for the bounds on the average gain.  The solver and the random numbers are those of dropped.c, which is unchanged.
// build: gcc -O3 -march=native -fopenmp -shared -fPIC -o libengine.so engine.c -lm
#include "dropped.c"

/* ---------------- rolling forecasts ---------------- */
/* elastic net by coordinate descent: penalty lam * (l1 |b| + (1 - l1) b^2 / 2); l1 = 1 is the Lasso */
static void cd_enet(work_t *w, double lam, double l1) {
  if (l1 >= 1) { cd_solve(w, lam); return; }
  int p = w->p; double *g = w->g, *beta = w->beta, a = lam * l1, shrink = 1 / (1 + lam * (1 - l1));
  for (int sweep = 0; sweep < 100000; sweep++) {
    double md = 0;
    for (int j = 0; j < p; j++) {
      if (w->sd[j] <= 0) continue;
      double old = beta[j], nw = soft(g[j] + old, a) * shrink;
      if (nw != old) { gram_col(w, j); double d = nw - old; const double *gj = w->G + (size_t)j * p; for (int k = 0; k < p; k++) g[k] -= d * gj[k]; beta[j] = nw; if (fabs(d) > md) md = fabs(d); }
    }
    if (md < 1e-11) return;
  }
}

/* ridge forecasts for nr penalties through the n x n kernel matrix */
static void ridge_all(work_t *w, int nr, const double *kap, double yb, double sy, double *out, double *K, double *A, double *r) {
  int n = w->n, p = w->p;
  for (int i = 0; i < n * n; i++) K[i] = 0;
  for (int j = 0; j < p; j++) { if (w->sd[j] <= 0) continue; const double *z = w->Z + (size_t)j * n; for (int a = 0; a < n; a++) { double za = z[a]; for (int b = 0; b <= a; b++) K[a * n + b] += za * z[b]; } }
  for (int l = 0; l < nr; l++) {
    for (int a = 0; a < n; a++) { for (int b = 0; b <= a; b++) A[a * n + b] = K[a * n + b] + (a == b ? kap[l] : 0); r[a] = w->b[a]; }
    chol_solve(n, A, r); double f = 0;
    for (int j = 0; j < p; j++) { if (w->sd[j] <= 0) continue; const double *z = w->Z + (size_t)j * n; double s = 0; for (int a = 0; a < n; a++) s += z[a] * r[a]; f += s * w->u[j]; }
    out[l] = yb + sy * f;
  }
}

/* Real-time version of pipeline().  avail[t] = 1 if a candidate forecast for month t can be made with what is known at the end of month t-1.
   The penalty minimises the squared error of the last cvw candidate forecasts whose outcome is known; there is no tuned forecast before cvw of them exist.
   mode 0: y is given.  mode 1: theta[t] q[t] is added to y[t].  mode 2: y[t] = B[t] + theta[t] q[t] + xi[t] from the first tuned month on,
   so that the conditional mean of the forecast error is theta[t] q[t] exactly.
   Outputs: candidate forecasts, trailing mean, equal-weighted combination of the one-predictor forecasts, tuned forecast B, corrections from the residual of the
   baseline (q) and from the residual of the mean (qm), counts of selected, watched and eligible predictors, and candidate ridge forecasts (if nr > 0). */
int pipeline_rt(int T, int p, const double *X, double *y, const int *avail, int n, int nl, const double *lam, double l1, int cvw, int watch, double ridge,
                int mode, const double *theta, const double *xi, int nr, const double *kap,
                double *pred, double *mean, double *comb, int *choice, double *B, double *q, double *qm, int *nS, int *nW, int *nE, double *pr) {
  work_t *w = wk_new(n, p); int first = n + 1; int *last = malloc(sizeof(int) * p), *hist = malloc(sizeof(int) * T), nh = 0; for (int j = 0; j < p; j++) last[j] = -1000000;
  double *bc = malloc(sizeof(double) * p), *gc = malloc(sizeof(double) * p), *c0 = malloc(sizeof(double) * p); int *W = malloc(sizeof(int) * p);
  double *A = malloc(sizeof(double) * (size_t)p * p), *rhs = malloc(sizeof(double) * p), *rh2 = malloc(sizeof(double) * p), *A2 = malloc(sizeof(double) * (size_t)p * p);
  double *K = nr ? malloc(sizeof(double) * n * n) : NULL, *KA = nr ? malloc(sizeof(double) * n * n) : NULL, *kr = nr ? malloc(sizeof(double) * n) : NULL;
  for (int t = 0; t < T; t++) { mean[t] = comb[t] = B[t] = q[t] = qm[t] = NAN; choice[t] = nS[t] = nW[t] = nE[t] = -1; for (int l = 0; l < nl; l++) pred[t * nl + l] = NAN; for (int l = 0; l < nr; l++) pr[t * nr + l] = NAN; }
  for (int t = first; t < T; t++) {
    if (!avail[t]) continue;
    double yb = 0; for (int i = 0; i < n; i++) yb += y[t - n + i]; yb /= n; double sv = 0; for (int i = 0; i < n; i++) { double d = y[t - n + i] - yb; sv += d * d; } double sy = sqrt(sv / n);
    for (int i = 0; i < n; i++) w->b[i] = (y[t - n + i] - yb) / sy;
    int ne = 0; double cu = 0;
    for (int j = 0; j < p; j++) {
      double m = 0; for (int i = 0; i < n; i++) m += X[(size_t)(t - n - 1 + i) * p + j]; m /= n; double v = 0; for (int i = 0; i < n; i++) { double d = X[(size_t)(t - n - 1 + i) * p + j] - m; v += d * d; }
      double sd = sqrt(v / n), xl = X[(size_t)(t - 1) * p + j]; w->mu[j] = m; w->sd[j] = (sd > 1e-12 && isfinite(xl)) ? sd : 0; double *z = w->Z + (size_t)j * n, c = 0;
      if (w->sd[j] > 0) { for (int i = 0; i < n; i++) { z[i] = (X[(size_t)(t - n - 1 + i) * p + j] - m) / sd; c += z[i] * w->b[i]; } w->u[j] = (xl - m) / sd; ne++; cu += c / n * w->u[j]; } else { for (int i = 0; i < n; i++) z[i] = 0; w->u[j] = 0; }
      w->c[j] = c / n; }
    memcpy(w->g, w->c, sizeof(double) * p); memcpy(c0, w->c, sizeof(double) * p); memset(w->beta, 0, sizeof(double) * p); memset(w->have, 0, p);
    mean[t] = yb; nE[t] = ne; comb[t] = yb + sy * (ne ? cu / ne : 0);
    int ch = -1; if (nh >= cvw) { double best = INFINITY; for (int l = nl - 1; l >= 0; l--) { double s = 0; for (int a = nh - cvw; a < nh; a++) { int i = hist[a]; double d = y[i] - pred[i * nl + l]; s += d * d; } if (s < best) { best = s; ch = l; } } }
    for (int l = nl - 1; l >= 0; l--) { cd_enet(w, lam[l], l1); double f = 0; for (int j = 0; j < p; j++) if (w->beta[j] != 0) f += w->beta[j] * w->u[j]; pred[t * nl + l] = yb + sy * f; if (l == ch) { memcpy(bc, w->beta, sizeof(double) * p); memcpy(gc, w->g, sizeof(double) * p); } }
    if (nr) ridge_all(w, nr, kap, yb, sy, pr + (size_t)t * nr, K, KA, kr);
    if (ch >= 0) {
      choice[t] = ch; B[t] = pred[t * nl + ch]; int ns = 0, nw = 0; for (int j = 0; j < p; j++) { if (fabs(bc[j] * sy) > 1e-8) ns++; else if (w->sd[j] > 0 && last[j] >= t - watch) W[nw++] = j; }
      nS[t] = ns; nW[t] = nw; q[t] = qm[t] = 0;
      if (nw > 0) { for (int a = 0; a < nw; a++) { rhs[a] = n * sy * gc[W[a]]; rh2[a] = n * sy * c0[W[a]]; gram_col(w, W[a]); for (int c = 0; c < nw; c++) A[a * nw + c] = n * w->G[(size_t)W[a] * p + W[c]] + (a == c ? ridge : 0); } memcpy(A2, A, sizeof(double) * nw * nw);
        chol_solve(nw, A, rhs); chol_solve(nw, A2, rh2); double s = 0, s2 = 0; for (int a = 0; a < nw; a++) { s += rhs[a] * w->u[W[a]]; s2 += rh2[a] * w->u[W[a]]; } q[t] = s; qm[t] = s2; }
      for (int j = 0; j < p; j++) if (fabs(bc[j] * sy) > 1e-8) last[j] = t;
      if (mode == 1) { y[t] += theta[t] * q[t]; } else if (mode == 2) { y[t] = B[t] + theta[t] * q[t] + xi[t]; } }
    if (isfinite(y[t])) hist[nh++] = t;
  }
  wk_free(w); free(last); free(hist); free(bc); free(gc); free(c0); free(W); free(A); free(A2); free(rhs); free(rh2); free(K); free(KA); free(kr); return 0; }

/* ---------------- outcomes with an exactly known conditional mean ----------------
   Every month the baseline B (mean of the last 120 outcomes), the correction q, the alignment theta and the volatility sigma are functions of the past;
   then y = B + theta q + sigma eps is drawn.  The alignment is therefore theta by construction, and the innovation variance sigma^2 is known.
   par: 0 T, 1 share of list months, 2 mean run, 3 E q^2 on list months, 4 log-sd of |q|, 5 mean innovation variance,
        6 volatility: 0 constant, 1 GARCH(.08,.90), 2 the same with level breaks (variance x par[7], switching with probability par[8] a month), 3 two regimes (variance ratio par[7], entry par[8], exit par[9])
        10 innovations: 0 normal, 1 t5, 2 skewed t (Fernandez-Steel, gamma = par[11], df = par[12]), 3 rare losses (-3 with probability .1)
        13 alignment: 0 constant par[14]; 1 switches between par[14] and par[15] at random dates (mean duration par[16]); 2 linear from par[14] to par[15]; 3 par[14] in calm and par[15] in turbulent months (12-month above 120-month variance)
        17 reaction of the design to its own success, 18 sign of q: 0 new sign with every run, 1 always positive
        19 variance estimate divided by this number, 20 log-sd of a random error in the variance estimate, 21 alpha, 22 c of the gate, 23 damped bets, 24 c of the average bounds, 25 1: volatility known (the estimate equals sigma^2)
   out: NO numbers per path, see NAMES in simulate.py */
#define NO 62
#define NL8 8
static double skewt(rng_t *r, double ga, double nu, double m, double s) { double w = 2 * rgamma1(r, nu / 2), t = fabs(rnorm(r)) / sqrt(w / nu), x = runif(r) < ga * ga / (1 + ga * ga) ? ga * t : -t / ga; return (x - m) / s; }
int mc_exact(int R, uint64_t seed, const double *par, double *out) {
  int T = (int)par[0], N = T + 120, vol = (int)par[6], kind = (int)par[10], pat = (int)par[13], onesign = (int)par[18], damp = (int)par[23], known = (int)par[25];
  double pon = par[1], run = par[2], c0 = sqrt(par[3]) * exp(-par[4] * par[4]), lsd = par[4], s2 = par[5], ga = par[11], nu = par[12], fb = par[17], alpha = par[21], c = par[22], ca = par[24], h0 = log(1 / alpha), sm = 0, ss = 1;
  if (kind == 2) { double M1 = 2 * sqrt(nu) * exp(lgamma((nu + 1) / 2) - lgamma(nu / 2)) / (sqrt(M_PI) * (nu - 1)), M2 = nu / (nu - 2); sm = M1 * (ga - 1 / ga); ss = sqrt(M2 * (ga * ga * ga + 1 / (ga * ga * ga)) / (ga + 1 / ga) - sm * sm); }
  double level = vol == 2 ? 2 / (1 + par[7]) : 1, calm = vol == 3 ? 1 / (1 + (par[7] - 1) * par[8] / (par[8] + par[9])) : 1; static const double tu[4] = {0, .5, .5, .25}, dir[4] = {1, 1, -1, -1};
  #pragma omp parallel for schedule(dynamic, 16)
  for (int r = 0; r < R; r++) { rng_t g; rng_seed(&g, seed + 15485863ULL * (uint64_t)r); double *y = malloc(sizeof(double) * N), *gn = calloc(T, sizeof(double)), *o = out + (size_t)r * NO; for (int k = 0; k < NO; k++) o[k] = -1;
    double h = s2, xprev = 0; int hi = 0, on = runif(&g) < pon, reg = 0; double sgn = onesign || runif(&g) < .5 ? 1 : -1, z = rnorm(&g), LS[4][4] = {{0}}, LV[4][4] = {{0}}; int dS[4] = {0}, dV[4] = {0}, dB[4] = {0};
    double Du[2][NL8] = {{0}}, Dd[2][NL8] = {{0}}, Ba[2] = {0}, A[2] = {0}, r0[2] = {0}; int fv[2][8]; memset(fv, 0, sizeof(fv)); double SZ = 0, It = 0, Ih = 0, SX = 0, S2 = 0, ratio = 0, slack = 0, smax = 0; int cnt = 0;
    for (int t = -120; t < T; t++) { int u = t + 120;
      if (vol == 1 || vol == 2) { if (vol == 2 && runif(&g) < par[8]) hi = !hi; double base = s2 * level * (vol == 2 && hi ? par[7] : 1); if (t == -120) h = base; else h = base * .02 + .08 * xprev * xprev + .90 * h; } else if (vol == 3) { hi = hi ? !(runif(&g) < par[9]) : runif(&g) < par[8]; h = s2 * calm * (hi ? par[7] : 1); } else h = s2;
      double ep = kind == 0 ? rnorm(&g) : kind == 1 ? rinnov(&g, 1) : kind == 2 ? skewt(&g, ga, nu, sm, ss) : (runif(&g) < .1 ? -3 : 1.0 / 3); double xi = sqrt(h) * ep; xprev = xi;
      if (t < 0) { y[u] = .5 + xi; continue; }
      double B = 0; for (int i = u - 120; i < u; i++) B += y[i]; B /= 120; double v120 = tvar(y, u, 120), v12 = tvar(y, u, 12), v = known ? h : (v12 > v120 ? v12 : v120) / par[19]; if (par[20] > 0) v *= exp(par[20] * rnorm(&g) - par[20] * par[20] / 2);
      double G = 0; for (int i = t - 12; i < t; i++) if (i >= 0) G += gn[i]; double react = fb * tanh(G);
      if (on) { if (runif(&g) < exp(-react) / run) on = 0; } else if (runif(&g) < exp(react) * pon / ((1 - pon) * run)) { on = 1; if (!onesign) sgn = runif(&g) < .5 ? 1 : -1; }
      z = .7 * z + sqrt(.51) * rnorm(&g); double q = on ? sgn * c0 * exp(lsd * z + react) : 0; if (pat == 1 && runif(&g) < 1 / par[16]) reg = !reg;
      double th = pat == 0 ? par[14] : pat == 1 ? (reg ? par[15] : par[14]) : pat == 2 ? par[14] + (par[15] - par[14]) * t / (double)T : (v12 > v120 ? par[15] : par[14]);
      double e = th * q + xi; y[u] = B + e; if (q == 0) continue; double io = q * q / v; gn[t] = q * e / v; cnt++; It += q * q / h; Ih += io; SX += q * e / v; S2 += io; ratio += e * e / v * io; SZ += (q * e / v) * (q * e / v); if (cnt >= 24 && o[60] < 0 && SX > 1.6448536269514722 * sqrt(SZ)) o[60] = t + 1; if (cnt >= 24 && o[61] < 0 && -SX > 1.6448536269514722 * sqrt(SZ)) o[61] = t + 1; slack += io * (h / v - c) / 2; if (slack > smax) smax = slack;
      for (int k = 0; k < 4; k++) { double zz = dir[k] * q * (e - tu[k] * q) / v; for (int b = 0; b < 4; b++) { double gb = damp ? GG[b] / (c + GG[b] * GG[b] * io) : GG[b], w = gb * zz; LS[k][b] += stepS(w); LV[k][b] += stepV(w) - log1p(c * gb * gb * io / 2); }
        if (!dS[k] && lse4(LS[k]) >= h0) { dS[k] = 1; o[3 * k + 1] = t + 1; o[12 + 3 * k + 1] = It; } if (!dV[k] && lse4(LV[k]) >= h0) { dV[k] = 1; o[3 * k + 2] = t + 1; o[12 + 3 * k + 2] = It; } if (!dB[k] && dS[k] && dV[k]) { dB[k] = 1; o[3 * k] = t + 1; o[12 + 3 * k] = It; } }
      for (int j = 0; j < 2; j++) { double X = j ? q * e : q * e / v, b = j ? q * q : io, s = j ? q * q * v : io; if (r0[j] == 0) r0[j] = b / s; Ba[j] += b; A[j] += b * th; double tb = A[j] / Ba[j]; double lu[NL8], ld[NL8]; static const double at[6] = {.5, .25, 0, 0, .25, .5};
        for (int k = 0; k < NL8; k++) { double l = r0[j] * ldexp(1, 1 - k); Du[j][k] += stepV(l * X) - ca * l * l * s / 2; Dd[j][k] += stepV(-l * X) - ca * l * l * s / 2; }
        #define LM(a) ({ double m_ = a[0]; for (int k_ = 1; k_ < NL8; k_++) if (a[k_] > m_) m_ = a[k_]; double s_ = 0; for (int k_ = 0; k_ < NL8; k_++) s_ += exp(a[k_] - m_); m_ + log(s_ / NL8); })
        for (int k = 0; k < NL8; k++) { double l = r0[j] * ldexp(1, 1 - k); lu[k] = Du[j][k] - l * tb * Ba[j]; ld[k] = Dd[j][k] + l * tb * Ba[j]; } if (LM(lu) >= h0) fv[j][0] = 1; if (LM(ld) >= h0) fv[j][1] = 1;
        for (int m = 0; m < 6; m++) { double a_[NL8]; for (int k = 0; k < NL8; k++) { double l = r0[j] * ldexp(1, 1 - k); a_[k] = m < 3 ? Dd[j][k] + l * at[m] * Ba[j] : Du[j][k] - l * at[m] * Ba[j]; } int ok = LM(a_) >= h0; if (ok && o[24 + 8 * j + 2 + m] < 0) o[24 + 8 * j + 2 + m] = t + 1; if (t >= 0) o[40 + 6 * j + m] = ok; } }
    }
    for (int j = 0; j < 2; j++) { o[24 + 8 * j] = fv[j][0]; o[24 + 8 * j + 1] = fv[j][1]; o[52 + j] = Ba[j] > 0 ? A[j] / Ba[j] : NAN; }
    o[54] = It; o[55] = Ih; o[56] = Ih > 0 ? SX / Ih : NAN; o[57] = S2 > 0 ? ratio / S2 : NAN; o[58] = smax; o[59] = cnt; free(y); free(gn);
  } return 0; }
