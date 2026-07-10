/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1499
 * Dataset record id: teacher::codenet_35b57bd308f91176_variant_a::grounded_direct_v1
 * sample_id: codenet_35b57bd308f91176_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int reduce_strided_triplets(const int *data, int n, int stride, int lower, int upper) {
    int score = 0;
    if (data == 0 || n <= 0 || stride <= 0 || lower > upper) {
        return 0;
    }

    for (int offset = 0; offset < stride && offset < n; ++offset) {
        for (int i = offset; i < n; i += stride) {
            int a = *(data + i);
            if (a > upper) {
                continue;
            }

            for (int j = i + stride; j < n; j += stride) {
                int ab = a + *(data + j);
                if (ab > upper) {
                    continue;
                }

                for (int k = j + stride; k < n; k += stride) {
                    int s = ab + *(data + k);
                    if (s < lower || s > upper) {
                        continue;
                    }
                    score += s - lower + 1;
                }
            }
        }
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_triplets(const int *data, int n, int stride, int lower, int upper)
{
    int score = 0;
    if (data == 0 || n <= 0 || stride <= 0 || lower > upper) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    int limit_off = (stride < n) ? stride : n;

    for (int offset = 0; offset < limit_off; ++offset) {
        for (int i = offset; i < n; i += stride) {
            int a = data[i];
            if (a > upper) {
                continue;
            }

            for (int j = i + stride; j < n; j += stride) {
                int ab = a + data[j];
                if (ab > upper) {
                    continue;
                }

                int start_k = j + stride;
                if (start_k >= n) {
                    continue;
                }

                int count_k = (n - start_k + stride - 1) / stride;
                const int32_t *p = (const int32_t *)(data + start_k);

                size_t vlmax = __riscv_vsetvl_e32m1((size_t)count_k);
                vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vacc = vzero;

                for (int t = 0; t < count_k; t += (int)vlmax) {
                    int rem = count_k - t;
                    vbool32_t m_tail =
                        __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

                    vint32m1_t vk =
                        __riscv_vlse32_v_i32m1_m(m_tail, p, byte_stride, vlmax);
                    vint32m1_t vs = __riscv_vadd_vx_i32m1(vk, (int32_t)ab, vlmax);

                    vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vs, (int32_t)lower, vlmax);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vs, (int32_t)upper, vlmax);
                    vbool32_t m_in = __riscv_vmand_mm_b32(m_ge, m_le, vlmax);
                    vbool32_t m = __riscv_vmand_mm_b32(m_tail, m_in, vlmax);

                    vint32m1_t vcontrib =
                        __riscv_vadd_vx_i32m1(__riscv_vsub_vx_i32m1(vs, (int32_t)lower, vlmax),
                                              1, vlmax);
                    vacc = __riscv_vadd_vv_i32m1_mu(m, vacc, vacc, vcontrib, vlmax);

                    p += (ptrdiff_t)vlmax * (ptrdiff_t)stride;
                }

                vint32m1_t vscore =
                    __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
                score += (int)__riscv_vmv_x_s_i32m1_i32(vscore);
            }
        }
    }

    return score;
}
