/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4563
 * Dataset record id: teacher::codenet_b04a16e962de2238_variant_a::grounded_direct_v1
 * sample_id: codenet_b04a16e962de2238_variant_a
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
int reduce_strided_prime_segments(const int *data, int n, int stride, int *tag, long long *sum_out) {
    if (sum_out == 0 || data == 0 || tag == 0 || n <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        return 0;
    }

    long long sum = 0;
    int prime_count = 0;

    for (int i = 0; i < n; ++i) {
        tag[i] = 0;
    }

    for (int lane = 0; lane < stride; ++lane) {
        for (int idx = lane; idx < n; idx += stride) {
            int x = data[idx];
            if (x < 2) {
                tag[idx] = 0;
                continue;
            }

            int is_prime = 1;
            for (int d = 2; d <= x / d; ++d) {
                if (x % d == 0) {
                    is_prime = 0;
                    break;
                }
            }

            if (is_prime) {
                tag[idx] = 1;
                sum += (long long)x;
                prime_count += 1;
            } else if ((x & 1) == 0) {
                tag[idx] = -1;
            }
        }
    }

    *sum_out = sum;
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_strided_prime_segments(const int *data, int n, int stride, int *tag, long long *sum_out)
{
    if (sum_out == 0 || data == 0 || tag == 0 || n <= 0 || stride <= 0) {
        if (sum_out != 0) {
            *sum_out = 0;
        }
        return 0;
    }

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        __riscv_vse32_v_i32m1((int32_t *)(tag + i), __riscv_vmv_v_x_i32m1(0, vl), vl);
        i += (int)vl;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint64m2_t vsum_acc = __riscv_vmv_v_x_i64m2(0, vlmax);
    vint32m1_t vcnt_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int lane = 0; lane < stride; ++lane) {
        if (lane >= n) {
            break;
        }

        int lane_elems = (n - lane + stride - 1) / stride;
        int processed = 0;

        while (processed < lane_elems) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_elems - processed));

            const int32_t *data_base =
                (const int32_t *)(data + (ptrdiff_t)lane + (ptrdiff_t)processed * (ptrdiff_t)stride);
            vint32m1_t v = __riscv_vlse32_v_i32m1(data_base, byte_stride, vl);

            vbool32_t m_valid = __riscv_vmsgt_vx_i32m1_b32(v, 1, vl);
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t m_even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
            vbool32_t m_is2 = __riscv_vmseq_vx_i32m1_b32(v, 2, vl);

            vbool32_t m_valid_even = __riscv_vmand_mm_b32(m_valid, m_even, vl);
            vbool32_t m_composite_even =
                __riscv_vmand_mm_b32(m_valid_even, __riscv_vmnot_m_b32(m_is2, vl), vl);
            vbool32_t m_odd = __riscv_vmand_mm_b32(m_valid, __riscv_vmnot_m_b32(m_even, vl), vl);

            vbool32_t m_composite_odd =
                __riscv_vmseq_vx_i32m1_b32(__riscv_vmv_v_x_i32m1(0, vl), 1, vl);

            for (int d = 3;; d += 2) {
                int64_t d2_64 = (int64_t)d * (int64_t)d;
                if (d2_64 > 2147483647LL) {
                    break;
                }

                int d2 = (int)d2_64;
                vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(v, d2, vl);
                vbool32_t m_active =
                    __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
                vbool32_t m_check = __riscv_vmand_mm_b32(m_active, m_ge, vl);
                if (__riscv_vcpop_m_b32(m_check, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(v, d, vl);
                vbool32_t m_div0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t m_hit = __riscv_vmand_mm_b32(m_div0, m_check, vl);
                m_composite_odd = __riscv_vmor_mm_b32(m_composite_odd, m_hit, vl);
            }

            vbool32_t m_prime_odd =
                __riscv_vmand_mm_b32(m_odd, __riscv_vmnot_m_b32(m_composite_odd, vl), vl);
            vbool32_t m_prime = __riscv_vmor_mm_b32(m_is2, m_prime_odd, vl);

            vint32m1_t vtag = __riscv_vmv_v_x_i32m1(0, vl);
            vtag = __riscv_vmerge_vxm_i32m1(vtag, 1, m_prime, vl);
            vtag = __riscv_vmerge_vxm_i32m1(vtag, -1, m_composite_even, vl);

            int32_t *tag_base =
                (int32_t *)(tag + (ptrdiff_t)lane + (ptrdiff_t)processed * (ptrdiff_t)stride);
            __riscv_vsse32_v_i32m1(tag_base, byte_stride, vtag, vl);

            vint64m2_t v64 = __riscv_vsext_vf2_i64m2(v, vl);
            vsum_acc = __riscv_vadd_vv_i64m2_m(m_prime, vsum_acc, v64, vl);
            vcnt_acc = __riscv_vadd_vx_i32m1_m(m_prime, vcnt_acc, 1, vl);

            processed += (int)vl;
        }
    }

    long long sum = (long long)__riscv_vmv_x_s_i64m1_i64(
        __riscv_vredsum_vs_i64m2_i64m1(vsum_acc, __riscv_vmv_v_x_i64m1(0, 1), vlmax));
    int prime_count = (int)__riscv_vmv_x_s_i32m1_i32(
        __riscv_vredsum_vs_i32m1_i32m1(vcnt_acc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax));

    *sum_out = sum;
    return prime_count;
}
