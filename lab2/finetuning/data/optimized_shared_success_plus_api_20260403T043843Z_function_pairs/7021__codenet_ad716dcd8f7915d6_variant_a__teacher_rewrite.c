/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7021
 * Dataset record id: teacher::codenet_ad716dcd8f7915d6_variant_a::grounded_direct_v1
 * sample_id: codenet_ad716dcd8f7915d6_variant_a
 * split: val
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
int score_strided_digit_combinations(const int *data, int n, int stride, int cap, int *chosen_score) {
    if (data == 0 || chosen_score == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    long long total = 0;
    int valid_count = 0;
    int best = 0;
    int has_best = 0;

    for (int a = 0; a <= 9; ++a) {
        for (int b = 0; b <= 9; ++b) {
            for (int c = 0; c <= 9; ++c) {
                for (int d = 0; d <= 9; ++d) {
                    int idx = (a + b + c + d) * stride;
                    if (idx >= n) {
                        continue;
                    }

                    int v = *(data + idx);
                    if (v <= cap) {
                        total += v;
                        valid_count += 1;
                        if (!has_best || v > best) {
                            best = v;
                            has_best = 1;
                        }
                    }
                }
            }
        }
    }

    if (valid_count == 0) {
        *chosen_score = 0;
        return 0;
    }

    int mean = (int)(total / valid_count);
    *chosen_score = (best > mean) ? best : mean;
    return valid_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_digit_combinations(const int *data, int n, int stride, int cap, int *chosen_score)
{
    if (data == 0 || chosen_score == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int valid_count = 0;
    const int i32_min = (-2147483647 - 1);

    int max_sum = (n - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    const size_t vl = __riscv_vsetvl_e32m1(10);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vl);
    vint32m1_t vmax = __riscv_vmv_v_x_i32m1(i32_min, vl);

    for (int a = 0; a <= 9; ++a) {
        for (int b = 0; b <= 9; ++b) {
            for (int c = 0; c <= 9; ++c) {
                int base_sum = a + b + c;
                int d_max = max_sum - base_sum;
                if (d_max < 0) {
                    continue;
                }

                int count = (d_max < 9) ? (d_max + 1) : 10;
                int d = 0;
                while (d < count) {
                    const int rem = count - d;
                    vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vl);

                    const int *src = data + (base_sum + d) * stride;
                    vint32m1_t vs = __riscv_vlse32_v_i32m1_m(in_range, (const int32_t *)src, byte_stride, vl);

                    vbool32_t le_cap = __riscv_vmsle_vx_i32m1_b32(vs, cap, vl);
                    vbool32_t valid = __riscv_vmand_mm_b32(in_range, le_cap, vl);

                    vsum = __riscv_vwmacc_vx_i64m2_m(valid, vsum, 1, vs, vl);
                    valid_count += (int)__riscv_vcpop_m_b32(valid, vl);

                    vint32m1_t vsel = __riscv_vmerge_vxm_i32m1(vs, i32_min, valid, vl);
                    vmax = __riscv_vmax_vv_i32m1(vmax, vsel, vl);

                    d += (int)vl;
                }
            }
        }
    }

    if (valid_count == 0) {
        *chosen_score = 0;
        return 0;
    }

    {
        vint64m1_t vtotal = __riscv_vredsum_vs_i64m2_i64m1(vsum, __riscv_vmv_v_x_i64m1(0, 1), vl);
        long long total = (long long)__riscv_vmv_x_s_i64m1_i64(vtotal);

        vint32m1_t vbest = __riscv_vredmax_vs_i32m1_i32m1(vmax, __riscv_vmv_v_x_i32m1(i32_min, 1), vl);
        int best = (int)__riscv_vmv_x_s_i32m1_i32(vbest);

        int mean = (int)(total / valid_count);
        *chosen_score = (best > mean) ? best : mean;
    }

    return valid_count;
}
