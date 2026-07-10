/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6126
 * Dataset record id: teacher::codenet_79c846779c45e303_variant_b::whitelist_strict_v1
 * sample_id: codenet_79c846779c45e303_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
void prime_gated_stencil_sum(const int *src, int rows, int cols, int *dst, unsigned char *isprime) {
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i <= total; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    if (total >= 1) {
        isprime[1] = 0;
    }

    for (int x = 2; x <= total / x; ++x) {
        if (isprime[x]) {
            for (int y = x * x; y <= total; y += x) {
                isprime[y] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;
        for (int c = 0; c < cols; ++c) {
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;
            int sum = 0;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int idx1 = base + cc + 1;
                    if (isprime[idx1]) {
                        sum += src[base + cc];
                    }
                }
            }

            int center = r * cols + c;
            dst[center] = isprime[center + 1] ? sum : (sum - src[center]);
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void prime_gated_stencil_sum(const int *src, int rows, int cols, int *dst, unsigned char *isprime)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int total = rows * cols;
    for (int i = 0; i <= total; ++i) {
        isprime[i] = 1;
    }
    isprime[0] = 0;
    if (total >= 1) {
        isprime[1] = 0;
    }

    for (int x = 2; x <= total / x; ++x) {
        if (isprime[x]) {
            for (int y = x * x; y <= total; y += x) {
                isprime[y] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r0 = (r > 0) ? (r - 1) : r;
        int r1 = (r + 1 < rows) ? (r + 1) : r;

        int uniq_rows[3];
        int ucnt = 0;
        uniq_rows[ucnt++] = r0;
        if (r != r0) {
            uniq_rows[ucnt++] = r;
        }
        if (r1 != r && r1 != r0) {
            uniq_rows[ucnt++] = r1;
        }

        int g0[cols];
        int g1[cols];
        int g2[cols];
        int *gbufs[3] = { g0, g1, g2 };

        for (int u = 0; u < ucnt; ++u) {
            int base = uniq_rows[u] * cols;
            int *g = gbufs[u];
            for (int c = 0; c < cols; ++c) {
                g[c] = isprime[base + c + 1] ? src[base + c] : 0;
            }
        }

        int center_base = r * cols;

        {
            int c = 0;
            int c1 = (cols > 1) ? 1 : 0;
            int sum = 0;
            for (int u = 0; u < ucnt; ++u) {
                int *g = gbufs[u];
                for (int cc = 0; cc <= c1; ++cc) {
                    sum += g[cc];
                }
            }
            int center = center_base + c;
            dst[center] = isprime[center + 1] ? sum : (sum - src[center]);
        }

        if (cols > 2) {
            int c = 1;
            int n = cols - 2;
            while (n > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)n);
                vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl);

                for (int u = 0; u < ucnt; ++u) {
                    int *g = gbufs[u];
                    vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(g + c - 1), vl);
                    vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(g + c), vl);
                    vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(g + c + 1), vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vlft, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vmid, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                }

                vuint8mf4_t vprime = __riscv_vle8_v_u8mf4((const uint8_t *)(isprime + center_base + c + 1), vl);
                vbool32_t mprime = __riscv_vmsne_vx_u8mf4_b32(vprime, 0, vl);
                vbool32_t mnonprime = __riscv_vmnot_m_b32(mprime, vl);
                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + center_base + c), vl);
                vsum = __riscv_vsub_vv_i32m1_m(mnonprime, vsum, vsrc, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + center_base + c), vsum, vl);

                c += (int)vl;
                n -= (int)vl;
            }
        }

        if (cols > 1) {
            int c = cols - 1;
            int c0 = (cols > 1) ? (cols - 2) : 0;
            int sum = 0;
            for (int u = 0; u < ucnt; ++u) {
                int *g = gbufs[u];
                for (int cc = c0; cc <= c; ++cc) {
                    sum += g[cc];
                }
            }
            int center = center_base + c;
            dst[center] = isprime[center + 1] ? sum : (sum - src[center]);
        }
    }
}
