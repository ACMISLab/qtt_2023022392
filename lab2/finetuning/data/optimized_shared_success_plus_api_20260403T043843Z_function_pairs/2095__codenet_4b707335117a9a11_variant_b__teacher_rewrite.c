/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2095
 * Dataset record id: teacher::codenet_4b707335117a9a11_variant_b::grounded_direct_v1
 * sample_id: codenet_4b707335117a9a11_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: mat2d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
double matrix_pivot_block_stencil(int n, double mat[n][n], double tmp[n][n]) {
    const int block = 4;
    double checksum = 0.0;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = mat[col][col] >= 0.0 ? mat[col][col] : -mat[col][col];

        for (int r = col + 1; r < n; ++r) {
            double v = mat[r][col] >= 0.0 ? mat[r][col] : -mat[r][col];
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }

        if (pivot != col) {
            for (int c = 0; c < n; ++c) {
                double t = mat[col][c];
                mat[col][c] = mat[pivot][c];
                mat[pivot][c] = t;
            }
        }

        if (mat[col][col] != 0.0) {
            for (int r = col + 1; r < n; ++r) {
                double factor = mat[r][col] / mat[col][col];
                for (int c = col; c < n; ++c) {
                    mat[r][c] -= factor * mat[col][c];
                }
            }
        }
    }

    for (int bi = 0; bi < n; bi += block) {
        int i_end = bi + block;
        if (i_end > n) i_end = n;

        for (int bj = 0; bj < n; bj += block) {
            int j_end = bj + block;
            if (j_end > n) j_end = n;

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    double acc = 0.0;
                    int cnt = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ii = i + di;
                        if (ii < 0 || ii >= n) continue;

                        for (int dj = -1; dj <= 1; ++dj) {
                            int jj = j + dj;
                            if (jj < 0 || jj >= n) continue;
                            acc += mat[ii][jj];
                            ++cnt;
                        }
                    }

                    tmp[i][j] = acc / (double)cnt;
                    checksum += tmp[i][j] * (1.0 + 0.001 * (double)(i * n + j));
                }
            }
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double matrix_pivot_block_stencil(int n, double mat[n][n], double tmp[n][n])
{
    const int block = 4;
    double checksum = 0.0;

    for (int col = 0; col < n; ++col) {
        int pivot = col;
        double max_abs = mat[col][col] >= 0.0 ? mat[col][col] : -mat[col][col];

        for (int r = col + 1; r < n; ++r) {
            double v = mat[r][col] >= 0.0 ? mat[r][col] : -mat[r][col];
            if (v > max_abs) {
                max_abs = v;
                pivot = r;
            }
        }

        if (pivot != col) {
            for (int c = 0; c < n; ++c) {
                double t = mat[col][c];
                mat[col][c] = mat[pivot][c];
                mat[pivot][c] = t;
            }
        }

        if (mat[col][col] != 0.0) {
            for (int r = col + 1; r < n; ++r) {
                double factor = mat[r][col] / mat[col][col];
                for (int c = col; c < n; ++c) {
                    mat[r][c] -= factor * mat[col][c];
                }
            }
        }
    }

    size_t vlmax = __riscv_vsetvl_e64m1((size_t)n);
    vfloat64m1_t vcheck = __riscv_vfmv_v_f_f64m1(0.0, vlmax);

    for (int bi = 0; bi < n; bi += block) {
        int i_end = bi + block;
        if (i_end > n) i_end = n;

        for (int bj = 0; bj < n; bj += block) {
            int j_end = bj + block;
            if (j_end > n) j_end = n;

            for (int i = bi; i < i_end; ++i) {
                int vec_start = bj < 1 ? 1 : bj;
                int vec_end = j_end > (n - 1) ? (n - 1) : j_end;

                for (int j = bj; j < j_end; ++j) {
                    if (!(i > 0 && i < n - 1 && j >= vec_start && j < vec_end)) {
                        double acc = 0.0;
                        int cnt = 0;
                        for (int di = -1; di <= 1; ++di) {
                            int ii = i + di;
                            if (ii < 0 || ii >= n) continue;
                            for (int dj = -1; dj <= 1; ++dj) {
                                int jj = j + dj;
                                if (jj < 0 || jj >= n) continue;
                                acc += mat[ii][jj];
                                ++cnt;
                            }
                        }
                        tmp[i][j] = acc / (double)cnt;
                        checksum += tmp[i][j] * (1.0 + 0.001 * (double)(i * n + j));
                    }
                }

                if (i > 0 && i < n - 1 && vec_start < vec_end) {
                    int j = vec_start;
                    const double inv9 = 1.0 / 9.0;
                    while (j < vec_end) {
                        size_t vl = __riscv_vsetvl_e64m1((size_t)(vec_end - j));

                        vfloat64m1_t p0 = __riscv_vle64_v_f64m1(&mat[i - 1][j - 1], vl);
                        vfloat64m1_t p1 = __riscv_vle64_v_f64m1(&mat[i - 1][j], vl);
                        vfloat64m1_t p2 = __riscv_vle64_v_f64m1(&mat[i - 1][j + 1], vl);

                        vfloat64m1_t c0 = __riscv_vle64_v_f64m1(&mat[i][j - 1], vl);
                        vfloat64m1_t c1 = __riscv_vle64_v_f64m1(&mat[i][j], vl);
                        vfloat64m1_t c2 = __riscv_vle64_v_f64m1(&mat[i][j + 1], vl);

                        vfloat64m1_t n0 = __riscv_vle64_v_f64m1(&mat[i + 1][j - 1], vl);
                        vfloat64m1_t n1 = __riscv_vle64_v_f64m1(&mat[i + 1][j], vl);
                        vfloat64m1_t n2 = __riscv_vle64_v_f64m1(&mat[i + 1][j + 1], vl);

                        vfloat64m1_t s = __riscv_vfadd_vv_f64m1(p0, p1, vl);
                        s = __riscv_vfadd_vv_f64m1(s, p2, vl);
                        s = __riscv_vfadd_vv_f64m1(s, c0, vl);
                        s = __riscv_vfadd_vv_f64m1(s, c1, vl);
                        s = __riscv_vfadd_vv_f64m1(s, c2, vl);
                        s = __riscv_vfadd_vv_f64m1(s, n0, vl);
                        s = __riscv_vfadd_vv_f64m1(s, n1, vl);
                        s = __riscv_vfadd_vv_f64m1(s, n2, vl);

                        vfloat64m1_t avg = __riscv_vfmul_vf_f64m1(s, inv9, vl);
                        __riscv_vse64_v_f64m1(&tmp[i][j], avg, vl);

                        vuint64m1_t vid = __riscv_vid_v_u64m1(vl);
                        uint64_t base = (uint64_t)((long long)i * (long long)n + (long long)j);
                        vuint64m1_t idx = __riscv_vadd_vx_u64m1(vid, base, vl);
                        vfloat64m1_t w = __riscv_vfcvt_f_xu_v_f64m1(idx, vl);
                        w = __riscv_vfmul_vf_f64m1(w, 0.001, vl);
                        w = __riscv_vfadd_vf_f64m1(w, 1.0, vl);

                        vfloat64m1_t contrib = __riscv_vfmul_vv_f64m1(avg, w, vl);
                        vcheck = __riscv_vfadd_vv_f64m1(vcheck, contrib, vl);

                        j += (int)vl;
                    }
                }
            }
        }
    }

    if (vlmax > 0) {
        (void)__riscv_vsetvl_e64m1(vlmax);
        vfloat64m1_t red = __riscv_vfredusum_vs_f64m1_f64m1(vcheck, __riscv_vfmv_v_f_f64m1(0.0, vlmax), vlmax);
        double out[1];
        __riscv_vse64_v_f64m1(out, red, 1);
        checksum += out[0];
    }

    return checksum;
}
