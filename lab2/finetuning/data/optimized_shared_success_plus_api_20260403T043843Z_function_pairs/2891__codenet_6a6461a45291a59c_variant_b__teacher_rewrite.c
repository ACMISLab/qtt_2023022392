/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2891
 * Dataset record id: teacher::codenet_6a6461a45291a59c_variant_b::grounded_direct_v1
 * sample_id: codenet_6a6461a45291a59c_variant_b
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
int mark_prime_neighborhoods(const int *src, int rows, int cols, int *dst) {
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int k = 0; k < total; ++k) {
        dst[k] = 0;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    int prime_count = 0;
    for (int bi = 1; bi < rows - 1; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 1; bj < cols - 1; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                int row_base = i * cols;
                for (int j = bj; j < j_end; ++j) {
                    int idx = row_base + j;
                    int sum =
                        src[idx - cols - 1] + src[idx - cols] + src[idx - cols + 1] +
                        src[idx - 1] + src[idx] + src[idx + 1] +
                        src[idx + cols - 1] + src[idx + cols] + src[idx + cols + 1];

                    if (sum < 2) {
                        dst[idx] = 0;
                        continue;
                    }

                    int is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)sum; ++d) {
                        if (sum % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    dst[idx] = is_prime;
                    prime_count += is_prime;
                }
            }
        }
    }

    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mark_prime_neighborhoods(const int *src, int rows, int cols, int *dst)
{
    if (src == 0 || dst == 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    int total = rows * cols;
    for (int k = 0; k < total;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(total - k));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + k), vzero, vl);
        k += (int)vl;
    }

    if (rows < 3 || cols < 3) {
        return 0;
    }

    size_t vl4 = __riscv_vsetvl_e32m1(4);
    vint32m1_t vacc_count = __riscv_vmv_v_x_i32m1(0, vl4);
    vint32m1_t vzero4 = __riscv_vmv_v_x_i32m1(0, vl4);
    int scalar_count = 0;

    for (int bi = 1; bi < rows - 1; bi += 2) {
        int i_end = bi + 2;
        if (i_end > rows - 1) {
            i_end = rows - 1;
        }

        for (int bj = 1; bj < cols - 1; bj += 4) {
            int j_end = bj + 4;
            if (j_end > cols - 1) {
                j_end = cols - 1;
            }

            for (int i = bi; i < i_end; ++i) {
                const int *row_above = src + (i - 1) * cols;
                const int *row_mid = src + i * cols;
                const int *row_below = src + (i + 1) * cols;
                int row_base = i * cols;

                int j = bj;
                for (; j + 4 <= j_end; j += 4) {
                    int idx = row_base + j;

                    vint32m1_t vtl = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j - 1), vl4);
                    vint32m1_t vtc = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j), vl4);
                    vint32m1_t vtr = __riscv_vle32_v_i32m1((const int32_t *)(row_above + j + 1), vl4);
                    vint32m1_t vml = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + j - 1), vl4);
                    vint32m1_t vmc = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + j), vl4);
                    vint32m1_t vmr = __riscv_vle32_v_i32m1((const int32_t *)(row_mid + j + 1), vl4);
                    vint32m1_t vbl = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j - 1), vl4);
                    vint32m1_t vbc = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j), vl4);
                    vint32m1_t vbr = __riscv_vle32_v_i32m1((const int32_t *)(row_below + j + 1), vl4);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vtl, vtc, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vtr, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vml, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vmc, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vmr, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vbl, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vbc, vl4);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vbr, vl4);

                    vbool32_t m_prime = __riscv_vmsge_vx_i32m1_b32(vsum, 2, vl4);
                    vbool32_t m_eq2 = __riscv_vmseq_vx_i32m1_b32(vsum, 2, vl4);
                    vint32m1_t vand1 = __riscv_vand_vx_i32m1(vsum, 1, vl4);
                    vbool32_t m_odd = __riscv_vmseq_vx_i32m1_b32(vand1, 1, vl4);
                    vbool32_t m_keep = __riscv_vmor_mm_b32(m_eq2, m_odd, vl4);
                    m_prime = __riscv_vmand_mm_b32(m_prime, m_keep, vl4);

                    for (int d = 3;; d += 2) {
                        int dd = d * d;
                        vbool32_t m_ge_dd = __riscv_vmsge_vx_i32m1_b32(vsum, dd, vl4);
                        vbool32_t m_test = __riscv_vmand_mm_b32(m_prime, m_ge_dd, vl4);
                        if (__riscv_vcpop_m_b32(m_test, vl4) == 0) {
                            break;
                        }

                        vint32m1_t vrem = __riscv_vrem_vx_i32m1(vsum, d, vl4);
                        vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl4);
                        m_div0 = __riscv_vmand_mm_b32(m_div0, m_test, vl4);
                        vbool32_t m_not_div0 = __riscv_vmnot_m_b32(m_div0, vl4);
                        m_prime = __riscv_vmand_mm_b32(m_prime, m_not_div0, vl4);
                    }

                    vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero4, 1, m_prime, vl4);
                    __riscv_vse32_v_i32m1((int32_t *)(dst + idx), vflags, vl4);
                    vacc_count = __riscv_vadd_vv_i32m1(vacc_count, vflags, vl4);
                }

                for (; j < j_end; ++j) {
                    int idx = row_base + j;
                    int sum =
                        src[idx - cols - 1] + src[idx - cols] + src[idx - cols + 1] +
                        src[idx - 1] + src[idx] + src[idx + 1] +
                        src[idx + cols - 1] + src[idx + cols] + src[idx + cols + 1];

                    if (sum < 2) {
                        dst[idx] = 0;
                        continue;
                    }

                    int is_prime = 1;
                    for (int d = 2; (long long)d * (long long)d <= (long long)sum; ++d) {
                        if (sum % d == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    dst[idx] = is_prime;
                    scalar_count += is_prime;
                }
            }
        }
    }

    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc_count, vzero4, vl4);
    int prime_count = (int)__riscv_vmv_x_s_i32m1_i32(vred);
    prime_count += scalar_count;
    return prime_count;
}
