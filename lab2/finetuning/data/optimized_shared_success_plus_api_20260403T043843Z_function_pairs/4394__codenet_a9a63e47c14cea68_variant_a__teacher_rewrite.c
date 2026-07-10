/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4394
 * Dataset record id: teacher::codenet_a9a63e47c14cea68_variant_a::grounded_direct_v1
 * sample_id: codenet_a9a63e47c14cea68_variant_a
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
int count_strided_quadruple_sums(const int *arr, int n, int step, int target, int *participation) {
    if (arr == 0 || participation == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        participation[i] = 0;
    }

    int matches = 0;

    for (int i = 0; i < n - 3; ++i) {
        int ai = arr[i * step];
        for (int j = i + 1; j < n - 2; ++j) {
            int aj = arr[j * step];
            for (int k = j + 1; k < n - 1; ++k) {
                int ak = arr[k * step];
                int partial = ai + aj + ak;
                for (int t = k + 1; t < n; ++t) {
                    int at = arr[t * step];
                    int sum = partial + at;
                    if (sum == target) {
                        ++matches;
                        participation[i] += 1;
                        participation[j] += 1;
                        participation[k] += 1;
                        participation[t] += 1;
                    } else if (sum < target) {
                        participation[t] += (target - sum) & 1;
                    }
                }
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_sums(const int *arr, int n, int step, int target, int *participation) {
    if (arr == 0 || participation == 0 || n <= 0 || step <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        participation[i] = 0;
    }

    int matches = 0;
    ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int);
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vint32m1_t vzero_all = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int i = 0; i < n - 3; ++i) {
        int ai = arr[i * step];
        for (int j = i + 1; j < n - 2; ++j) {
            int aj = arr[j * step];
            for (int k = j + 1; k < n - 1; ++k) {
                int ak = arr[k * step];
                int partial = ai + aj + ak;

                vint32m1_t vmatch_acc = vzero_all;
                int t = k + 1;
                while (t < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - t));
                    vint32m1_t vat = __riscv_vlse32_v_i32m1(arr + t * step, byte_stride, vl);
                    vint32m1_t vsum = __riscv_vadd_vx_i32m1(vat, partial, vl);

                    vbool32_t m_eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                    vbool32_t m_lt = __riscv_vmslt_vx_i32m1_b32(vsum, target, vl);

                    vint32m1_t vpart = __riscv_vle32_v_i32m1((const int32_t *)(participation + t), vl);

                    vint32m1_t vpart_plus1 = __riscv_vadd_vx_i32m1(vpart, 1, vl);
                    vpart = __riscv_vmerge_vvm_i32m1(vpart, vpart_plus1, m_eq, vl);

                    vint32m1_t vtarget = __riscv_vmv_v_x_i32m1(target, vl);
                    vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vtarget, vsum, vl);
                    vint32m1_t vdelta = __riscv_vand_vx_i32m1(vdiff, 1, vl);
                    vint32m1_t vpart_add = __riscv_vadd_vv_i32m1(vpart, vdelta, vl);
                    vpart = __riscv_vmerge_vvm_i32m1(vpart, vpart_add, m_lt, vl);

                    __riscv_vse32_v_i32m1((int32_t *)(participation + t), vpart, vl);

                    vint32m1_t vmatch_inc = __riscv_vadd_vx_i32m1(vmatch_acc, 1, vl);
                    vmatch_acc = __riscv_vmerge_vvm_i32m1(vmatch_acc, vmatch_inc, m_eq, vl);

                    t += (int)vl;
                }

                vint32m1_t vmatch_sum = __riscv_vredsum_vs_i32m1_i32m1(vmatch_acc, vzero_all, vlmax);
                int32_t match_count32 = 0;
                __riscv_vse32_v_i32m1(&match_count32, vmatch_sum, 1);
                int match_count = (int)match_count32;
                if (match_count) {
                    matches += match_count;
                    participation[i] += match_count;
                    participation[j] += match_count;
                    participation[k] += match_count;
                }
            }
        }
    }

    return matches;
}
