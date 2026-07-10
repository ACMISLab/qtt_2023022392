/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3277
 * Dataset record id: teacher::codenet_7c3303c6524ae667_variant_a::grounded_direct_v1
 * sample_id: codenet_7c3303c6524ae667_variant_a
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
int count_increasing_digit_sums(int steps, int min_digit, int target_sum, int *workspace, int workspace_len) {
    if (steps <= 0 || target_sum < 0 || min_digit >= 9) {
        return 0;
    }

    int stride = target_sum + 1;
    int plane = 10 * stride;
    if (workspace_len < plane * 2) {
        return -1;
    }

    int *curr = workspace;
    int *next = workspace + plane;

    for (int i = 0; i < plane * 2; ++i) {
        workspace[i] = 0;
    }

    for (int d = min_digit + 1; d <= 9; ++d) {
        if (d <= target_sum) {
            curr[d * stride + d] = 1;
        }
    }

    for (int level = 1; level < steps; ++level) {
        for (int i = 0; i < plane; ++i) {
            next[i] = 0;
        }

        for (int last = 0; last <= 9; ++last) {
            int row = last * stride;
            for (int sum = 0; sum <= target_sum; ++sum) {
                int ways = curr[row + sum];
                if (ways == 0) {
                    continue;
                }

                for (int nd = last + 1; nd <= 9; ++nd) {
                    int ns = sum + nd;
                    if (ns > target_sum) {
                        break;
                    }
                    next[nd * stride + ns] += ways;
                }
            }
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    int total = 0;
    for (int last = 0; last <= 9; ++last) {
        total += curr[last * stride + target_sum];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_increasing_digit_sums(int steps, int min_digit, int target_sum, int *workspace, int workspace_len)
{
    if (steps <= 0 || target_sum < 0 || min_digit >= 9) {
        return 0;
    }

    int stride = target_sum + 1;
    int plane = 10 * stride;
    if (workspace_len < plane * 2) {
        return -1;
    }

    int *curr = workspace;
    int *next = workspace + plane;

    {
        int total_cells = plane * 2;
        for (int i = 0; i < total_cells;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total_cells - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(workspace + i), vz, vl);
            i += (int)vl;
        }
    }

    for (int d = min_digit + 1; d <= 9; ++d) {
        if (d <= target_sum) {
            curr[d * stride + d] = 1;
        }
    }

    ptrdiff_t byte_stride_nd = (ptrdiff_t)(stride + 1) * (ptrdiff_t)sizeof(int);

    for (int level = 1; level < steps; ++level) {
        for (int i = 0; i < plane;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(plane - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1((int32_t *)(next + i), vz, vl);
            i += (int)vl;
        }

        for (int last = 0; last <= 9; ++last) {
            int row = last * stride;
            for (int sum = 0; sum <= target_sum; ++sum) {
                int ways = curr[row + sum];
                if (ways == 0) {
                    continue;
                }

                int nd_start = last + 1;
                int nd_end = target_sum - sum;
                if (nd_end > 9) {
                    nd_end = 9;
                }
                if (nd_start > nd_end) {
                    continue;
                }

                int count = nd_end - nd_start + 1;
                int base_index = nd_start * stride + (sum + nd_start);
                int done = 0;
                while (done < count) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(count - done));
                    int *chunk_base = next + base_index + done * (stride + 1);
                    vint32m1_t vold = __riscv_vlse32_v_i32m1((const int32_t *)chunk_base, byte_stride_nd, vl);
                    vint32m1_t vnew = __riscv_vadd_vx_i32m1(vold, ways, vl);
                    __riscv_vsse32_v_i32m1((int32_t *)chunk_base, byte_stride_nd, vnew, vl);
                    done += (int)vl;
                }
            }
        }

        int *tmp = curr;
        curr = next;
        next = tmp;
    }

    int total = 0;
    for (int last = 0; last <= 9; ++last) {
        total += curr[last * stride + target_sum];
    }
    return total;
}
