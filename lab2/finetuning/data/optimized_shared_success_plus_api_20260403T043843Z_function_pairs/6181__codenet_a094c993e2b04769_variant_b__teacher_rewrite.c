/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6181
 * Dataset record id: teacher::codenet_a094c993e2b04769_variant_b::whitelist_strict_v1
 * sample_id: codenet_a094c993e2b04769_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
void rooted_neighborhood_blur(int rows, int cols,
                              const int parent[rows][cols],
                              const double src[rows][cols],
                              double dst[rows][cols]) {
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int next = parent[idx / cols][idx % cols];

            while (idx != next) {
                idx = next;
                next = parent[idx / cols][idx % cols];
            }

            int rr = idx / cols;
            int cc = idx % cols;
            double sum = 0.0;
            int count = 0;

            int dr = -1;
            while (dr <= 1) {
                int nr = rr + dr;
                if (nr >= 0 && nr < rows) {
                    int dc = -1;
                    while (dc <= 1) {
                        int nc = cc + dc;
                        if (nc >= 0 && nc < cols) {
                            sum += src[nr][nc];
                            count++;
                        }
                        dc++;
                    }
                }
                dr++;
            }

            dst[r][c] = (count > 0) ? (sum / (double)count) : src[r][c];
            c++;
        }
        r++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void rooted_neighborhood_blur(int rows, int cols, const int parent[rows][cols], const double src[rows][cols], double dst[rows][cols])
{
    const int *parent_flat = &parent[0][0];
    int r = 0;
    while (r < rows) {
        int c = 0;
        while (c < cols) {
            int idx = r * cols + c;
            int next = parent_flat[idx];

            while (idx != next) {
                idx = next;
                next = parent_flat[idx];
            }

            int rr = idx / cols;
            int cc = idx % cols;
            double sum = 0.0;
            int count = 0;

            if ((unsigned)(rr - 1) < (unsigned)(rows - 2) && (unsigned)(cc - 1) < (unsigned)(cols - 2)) {
                size_t vl = __riscv_vsetvl_e64m1(3);
                vfloat64m1_t vsum = __riscv_vfmv_v_f_f64m1(0.0, vl);

                const double *p0 = &src[rr - 1][cc - 1];
                const double *p1 = &src[rr][cc - 1];
                const double *p2 = &src[rr + 1][cc - 1];

                vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(p0, vl), vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(p1, vl), vl);
                vsum = __riscv_vfadd_vv_f64m1(vsum, __riscv_vle64_v_f64m1(p2, vl), vl);

                size_t vl1 = __riscv_vsetvl_e64m1(1);
                vfloat64m1_t vzero = __riscv_vfmv_v_f_f64m1(0.0, vl1);
                vfloat64m1_t vred = __riscv_vfredusum_vs_f64m1_f64m1(vsum, vzero, vl);
                double out;
                __riscv_vse64_v_f64m1(&out, vred, vl1);

                sum = out;
                count = 9;
            } else {
                int dr = -1;
                while (dr <= 1) {
                    int nr = rr + dr;
                    if (nr >= 0 && nr < rows) {
                        int dc = -1;
                        while (dc <= 1) {
                            int nc = cc + dc;
                            if (nc >= 0 && nc < cols) {
                                sum += src[nr][nc];
                                count++;
                            }
                            dc++;
                        }
                    }
                    dr++;
                }
            }

            dst[r][c] = (count > 0) ? (sum / (double)count) : src[r][c];
            c++;
        }
        r++;
    }
}
