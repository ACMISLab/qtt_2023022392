/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3059
 * Dataset record id: teacher::codenet_72335b39fd36b367_variant_a::grounded_direct_v1
 * sample_id: codenet_72335b39fd36b367_variant_a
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
int count_strided_k_sum(const int *values, int n, int stride, int k, int target, int *workspace, int workspace_len) {
    int rows, cols, need;
    int i, j, s, v, cur_base, prev_base;

    if (!values || !workspace || n <= 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    rows = k + 1;
    cols = target + 1;
    need = rows * cols;
    if (workspace_len < need) {
        return -1;
    }

    for (i = 0; i < need; ++i) {
        workspace[i] = 0;
    }
    workspace[0] = 1;

    for (i = 0; i < n; ++i) {
        v = values[i * stride];
        if (v < 0 || v > target) {
            continue;
        }
        for (j = k; j >= 1; --j) {
            cur_base = j * cols;
            prev_base = (j - 1) * cols;
            for (s = target; s >= v; --s) {
                workspace[cur_base + s] += workspace[prev_base + (s - v)];
            }
        }
    }

    return workspace[k * cols + target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_k_sum(const int *values, int n, int stride, int k, int target, int *workspace, int workspace_len)
{
    if (!values || !workspace || n <= 0 || stride <= 0 || k < 0 || target < 0) {
        return 0;
    }

    int rows = k + 1;
    int cols = target + 1;
    int need = rows * cols;
    if (workspace_len < need) {
        return -1;
    }

    for (int i = 0; i < need; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(need - i));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(workspace + i, vz, vl);
        i += (int)vl;
    }
    workspace[0] = 1;

    const int *p = values;
    for (int i = 0; i < n; ++i, p += stride) {
        int v = *p;
        if ((unsigned)v > (unsigned)target) {
            continue;
        }

        for (int j = k; j >= 1; --j) {
            int *cur = workspace + (j * cols);
            int *prev = cur - cols;

            for (int s = target; s >= v; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(s - v + 1));
                int start = s - (int)vl + 1;

                vint32m1_t vcur = __riscv_vle32_v_i32m1(cur + start, vl);
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + (start - v), vl);
                vcur = __riscv_vadd_vv_i32m1(vcur, vprev, vl);
                __riscv_vse32_v_i32m1(cur + start, vcur, vl);

                s -= (int)vl;
            }
        }
    }

    return workspace[k * cols + target];
}
