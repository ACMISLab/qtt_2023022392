/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3638
 * Dataset record id: teacher::codenet_8b894ace4334a5f4_variant_a::grounded_direct_v1
 * sample_id: codenet_8b894ace4334a5f4_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int find_strided_match_sum(const int *main_arr, int main_len,
                           const int *target_arr, int target_len,
                           int stride, int *matched_sum) {
    if (main_arr == 0 || target_arr == 0 || matched_sum == 0 ||
        main_len <= 0 || target_len <= 0 || stride <= 0) {
        return 0;
    }

    int start = 0;
    while (start < main_len) {
        int mi = start;
        int ti = 0;
        int sum = 0;

        while (ti < target_len) {
            if (mi >= main_len) {
                break;
            }

            int v_main = *(main_arr + mi);
            int v_target = *(target_arr + ti);

            if (v_main == v_target) {
                sum += v_main;
                mi += stride;
                ti += 1;
            } else {
                break;
            }
        }

        if (ti == target_len) {
            *matched_sum = sum;
            return 1;
        }

        start += 1;
    }

    *matched_sum = 0;
    return 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_strided_match_sum(const int *main_arr, int main_len, const int *target_arr, int target_len, int stride, int *matched_sum)
{
    if (main_arr == 0 || target_arr == 0 || matched_sum == 0 ||
        main_len <= 0 || target_len <= 0 || stride <= 0) {
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)target_len);

    int start = 0;
    while (start < main_len) {
        int mi = start;
        int ti = 0;
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);

        while (ti < target_len) {
            int remaining_main = main_len - mi;
            if (remaining_main <= 0) {
                break;
            }

            int remaining_target = target_len - ti;
            int max_by_main = ((remaining_main - 1) / stride) + 1;
            int request = remaining_target < max_by_main ? remaining_target : max_by_main;
            if (request <= 0) {
                break;
            }

            size_t vl = __riscv_vsetvl_e32m1((size_t)request);
            vint32m1_t vmain = __riscv_vlse32_v_i32m1(main_arr + mi, byte_stride, vl);
            vint32m1_t vtgt = __riscv_vle32_v_i32m1(target_arr + ti, vl);
            vbool32_t mm = __riscv_vmsne_vv_i32m1_b32(vmain, vtgt, vl);

            if (__riscv_vfirst_m_b32(mm, vl) >= 0) {
                break;
            }

            vacc = __riscv_vadd_vv_i32m1(vacc, vmain, vl);
            mi += stride * (int)vl;
            ti += (int)vl;
        }

        if (ti == target_len) {
            vint32m1_t vsum0 = __riscv_vmv_v_x_i32m1(0, vlmax);
            vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vacc, vsum0, vlmax);
            *matched_sum = __riscv_vmv_x_s_i32m1_i32(vsum);
            return 1;
        }

        start += 1;
    }

    *matched_sum = 0;
    return 0;
}
