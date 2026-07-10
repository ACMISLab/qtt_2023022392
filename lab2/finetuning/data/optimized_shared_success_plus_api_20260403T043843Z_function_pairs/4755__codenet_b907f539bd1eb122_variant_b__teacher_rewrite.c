/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4755
 * Dataset record id: teacher::codenet_b907f539bd1eb122_variant_b::grounded_direct_v1
 * sample_id: codenet_b907f539bd1eb122_variant_b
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
void accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst) {
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int x = *(src + rr * cols + cc);
                    int is_prime = (x >= 2);
                    for (int d = 2; is_prime && d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }
            *(dst + r * cols + c) = prime_count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighbors(const int *src, int rows, int cols, int *dst)
{
    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                int prime_count = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = r + dr;
                    if (rr < 0 || rr >= rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = c + dc;
                        if (cc < 0 || cc >= cols) {
                            continue;
                        }
                        int x = src[rr * cols + cc];
                        int is_prime = (x >= 2);
                        for (int d = 2; is_prime && d <= x / d; ++d) {
                            if (x % d == 0) {
                                is_prime = 0;
                            }
                        }
                        prime_count += is_prime;
                    }
                }
                dst[r * cols + c] = prime_count;
            }
        }
        return;
    }

    {
        int r = 0;
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int x = src[rr * cols + cc];
                    int is_prime = (x >= 2);
                    for (int d = 2; is_prime && d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }
            dst[r * cols + c] = prime_count;
        }
    }

    for (int r = 1; r < rows - 1; ++r) {
        {
            int c = 0;
            int prime_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int x = src[rr * cols + cc];
                    int is_prime = (x >= 2);
                    for (int d = 2; is_prime && d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }
            dst[r * cols + c] = prime_count;
        }

        int c = 1;
        while (c < cols - 1) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));
            const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            const vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vcount = vzero;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                for (int dc = -1; dc <= 1; ++dc) {
                    const int *base = src + rr * cols + (c + dc);
                    const vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)base, vl);
                    vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);

                    for (int d = 2;; ++d) {
                        const long long d2ll = (long long)d * (long long)d;
                        if (d2ll > 2147483647LL) {
                            break;
                        }
                        const int d2 = (int)d2ll;
                        const vbool32_t mge = __riscv_vmsge_vx_i32m1_b32(vx, d2, vl);
                        const vbool32_t mneed = __riscv_vmand_mm_b32(mprime, mge, vl);
                        if (__riscv_vcpop_m_b32(mneed, vl) == 0) {
                            break;
                        }

                        const vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, d, vl);
                        const vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                        const vbool32_t mbad = __riscv_vmand_mm_b32(mneed, mdiv0, vl);
                        const vbool32_t mnotbad = __riscv_vmnot_m_b32(mbad, vl);
                        mprime = __riscv_vmand_mm_b32(mprime, mnotbad, vl);
                    }

                    const vint32m1_t vp = __riscv_vmerge_vvm_i32m1(vzero, vone, mprime, vl);
                    vcount = __riscv_vadd_vv_i32m1(vcount, vp, vl);
                }
            }

            __riscv_vse32_v_i32m1((int32_t *)(dst + r * cols + c), vcount, vl);
            c += (int)vl;
        }

        {
            int c_right = cols - 1;
            int prime_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c_right + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int x = src[rr * cols + cc];
                    int is_prime = (x >= 2);
                    for (int d = 2; is_prime && d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }
            dst[r * cols + c_right] = prime_count;
        }
    }

    {
        int r = rows - 1;
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;
            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }
                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }
                    int x = src[rr * cols + cc];
                    int is_prime = (x >= 2);
                    for (int d = 2; is_prime && d <= x / d; ++d) {
                        if (x % d == 0) {
                            is_prime = 0;
                        }
                    }
                    prime_count += is_prime;
                }
            }
            dst[r * cols + c] = prime_count;
        }
    }
}
