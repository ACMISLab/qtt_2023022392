/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2147
 * Dataset record id: teacher::codenet_4de23266fe0dedd8_variant_b::grounded_direct_v1
 * sample_id: codenet_4de23266fe0dedd8_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int neighborhood_presence_sum(const int *matrix, unsigned int rows, unsigned int cols, int key, int *out_sum) {
    int matched = 0;

    for (unsigned int r = 0; r < rows; ++r) {
        for (unsigned int c = 0; c < cols; ++c) {
            int has_key = 0;
            int local_sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = (int)r + dr;
                if (rr < 0 || rr >= (int)rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = (int)c + dc;
                    if (cc < 0 || cc >= (int)cols) {
                        continue;
                    }

                    int value = matrix[(unsigned int)rr * cols + (unsigned int)cc];
                    local_sum += value;
                    if (value == key) {
                        has_key = 1;
                    }
                }
            }

            out_sum[r * cols + c] = has_key ? local_sum : 0;
            if (has_key) {
                ++matched;
            }
        }
    }

    return matched > 0 ? matched : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_presence_sum(const int *matrix, unsigned int rows, unsigned int cols, int key, int *out_sum)
{
    int matched = 0;

    for (unsigned int r = 0; r < rows; ++r) {
        if (rows >= 3 && cols >= 3 && r > 0 && (r + 1) < rows) {
            unsigned int c = 0;
            {
                int has_key = 0;
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = (int)r + dr;
                    if (rr < 0 || rr >= (int)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = (int)c + dc;
                        if (cc < 0 || cc >= (int)cols) {
                            continue;
                        }
                        int value = matrix[(unsigned int)rr * cols + (unsigned int)cc];
                        local_sum += value;
                        if (value == key) {
                            has_key = 1;
                        }
                    }
                }
                out_sum[r * cols + c] = has_key ? local_sum : 0;
                if (has_key) {
                    ++matched;
                }
            }

            c = 1;
            while (c + 1 < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                const int32_t *row0 = (const int32_t *)(matrix + ((r - 1) * cols + (c - 1)));
                const int32_t *row1 = (const int32_t *)(matrix + (r * cols + (c - 1)));
                const int32_t *row2 = (const int32_t *)(matrix + ((r + 1) * cols + (c - 1)));

                vint32m1_t sum = __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t v00 = __riscv_vle32_v_i32m1(row0, vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1(row0 + 1, vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1(row0 + 2, vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1(row1, vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1(row1 + 1, vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1(row1 + 2, vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1(row2, vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1(row2 + 1, vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1(row2 + 2, vl);

                sum = __riscv_vadd_vv_i32m1(sum, v00, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v01, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v02, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v10, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v11, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v12, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v20, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v21, vl);
                sum = __riscv_vadd_vv_i32m1(sum, v22, vl);

                vbool32_t mkey = __riscv_vmseq_vx_i32m1_b32(v00, key, vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v01, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v02, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v10, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v11, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v12, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v20, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v21, key, vl), vl);
                mkey = __riscv_vmor_mm_b32(mkey, __riscv_vmseq_vx_i32m1_b32(v22, key, vl), vl);

                vint32m1_t vout = __riscv_vmerge_vvm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), sum, mkey, vl);
                __riscv_vse32_v_i32m1((int32_t *)(out_sum + (r * cols + c)), vout, vl);
                matched += (int)__riscv_vcpop_m_b32(mkey, vl);

                c += (unsigned int)vl;
            }

            {
                unsigned int cr = cols - 1;
                int has_key = 0;
                int local_sum = 0;
                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = (int)r + dr;
                    if (rr < 0 || rr >= (int)rows) {
                        continue;
                    }
                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = (int)cr + dc;
                        if (cc < 0 || cc >= (int)cols) {
                            continue;
                        }
                        int value = matrix[(unsigned int)rr * cols + (unsigned int)cc];
                        local_sum += value;
                        if (value == key) {
                            has_key = 1;
                        }
                    }
                }
                out_sum[r * cols + cr] = has_key ? local_sum : 0;
                if (has_key) {
                    ++matched;
                }
            }
        } else {
            for (unsigned int c = 0; c < cols; ++c) {
                int has_key = 0;
                int local_sum = 0;

                for (int dr = -1; dr <= 1; ++dr) {
                    int rr = (int)r + dr;
                    if (rr < 0 || rr >= (int)rows) {
                        continue;
                    }

                    for (int dc = -1; dc <= 1; ++dc) {
                        int cc = (int)c + dc;
                        if (cc < 0 || cc >= (int)cols) {
                            continue;
                        }

                        int value = matrix[(unsigned int)rr * cols + (unsigned int)cc];
                        local_sum += value;
                        if (value == key) {
                            has_key = 1;
                        }
                    }
                }

                out_sum[r * cols + c] = has_key ? local_sum : 0;
                if (has_key) {
                    ++matched;
                }
            }
        }
    }

    return matched > 0 ? matched : -1;
}
