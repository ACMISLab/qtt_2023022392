/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0382
 * Dataset record id: teacher::codenet_06ac1825ba69e038_variant_b::grounded_direct_v1
 * sample_id: codenet_06ac1825ba69e038_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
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
void compute_two_hop_matrix(const unsigned char *adj, int *two_hop, int n, int stride)
{
    if (adj == 0 || two_hop == 0 || n <= 0 || stride < n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        int *out_row = two_hop + i * stride;
        for (int j = 0; j < n; ++j) {
            out_row[j] = 0;
        }
    }

    const int block = 16;
    for (int i = 0; i < n; ++i) {
        const unsigned char *row_i = adj + i * stride;
        int *out_row = two_hop + i * stride;

        for (int kb = 0; kb < n; kb += block) {
            int k_end = kb + block;
            if (k_end > n) {
                k_end = n;
            }

            for (int jb = 0; jb < n; jb += block) {
                int j_end = jb + block;
                if (j_end > n) {
                    j_end = n;
                }

                for (int k = kb; k < k_end; ++k) {
                    int aik = (int)row_i[k];
                    if (aik == 0) {
                        continue;
                    }
                    const unsigned char *row_k = adj + k * stride;
                    for (int j = jb; j < j_end; ++j) {
                        out_row[j] += aik * (int)row_k[j];
                    }
                }
            }
        }

        out_row[i] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void compute_two_hop_matrix(const unsigned char *adj, int *two_hop, int n, int stride)
{
    if (adj == 0 || two_hop == 0 || n <= 0 || stride < n) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        int *out_row = two_hop + i * stride;
        for (int j = 0; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m4((size_t)(n - j));
            vint32m4_t zeros = __riscv_vmv_v_x_i32m4(0, vl);
            __riscv_vse32_v_i32m4(out_row + j, zeros, vl);
            j += (int)vl;
        }
    }

    const int block = 16;
    for (int i = 0; i < n; ++i) {
        const unsigned char *row_i = adj + i * stride;
        int *out_row = two_hop + i * stride;

        for (int kb = 0; kb < n; kb += block) {
            int k_end = kb + block;
            if (k_end > n) {
                k_end = n;
            }

            for (int jb = 0; jb < n; jb += block) {
                int j_end = jb + block;
                if (j_end > n) {
                    j_end = n;
                }

                for (int k = kb; k < k_end; ++k) {
                    int aik = (int)row_i[k];
                    if (aik == 0) {
                        continue;
                    }

                    const unsigned char *row_k = adj + k * stride;
                    for (int j = jb; j < j_end; ) {
                        size_t vl = __riscv_vsetvl_e32m4((size_t)(j_end - j));
                        vuint32m4_t vout = __riscv_vle32_v_u32m4((const uint32_t *)(out_row + j), vl);
                        vuint8m1_t vk8 = __riscv_vle8_v_u8m1(row_k + j, vl);
                        vuint32m4_t vk32 = __riscv_vzext_vf4_u32m4(vk8, vl);
                        vuint32m4_t vadd = __riscv_vmul_vx_u32m4(vk32, (uint32_t)aik, vl);
                        vout = __riscv_vadd_vv_u32m4(vout, vadd, vl);
                        __riscv_vse32_v_u32m4((uint32_t *)(out_row + j), vout, vl);
                        j += (int)vl;
                    }
                }
            }
        }

        out_row[i] = 0;
    }
}
