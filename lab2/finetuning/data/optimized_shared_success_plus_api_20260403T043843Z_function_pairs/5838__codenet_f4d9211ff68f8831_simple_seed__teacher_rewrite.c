/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5838
 * Dataset record id: teacher::codenet_f4d9211ff68f8831_simple_seed::grounded_direct_v1
 * sample_id: codenet_f4d9211ff68f8831_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
void B_sort(int *restrict data, int n) {
    int tmp;
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (data[i] < data[j]) {
                tmp = data[i];
                data[i] = data[j];
                data[j] = tmp;
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void B_sort(int *restrict data, int n)
{
    if (n <= 1) return;

    for (int i = 0; i < n - 1; ++i) {
        int cur = data[i];

        for (int j = i + 1; j < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(data + j), vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, cur, vl);
            long k = __riscv_vfirst_m_b32(m_gt, vl);
            if (k < 0) {
                j += (int)vl;
                continue;
            }

            int idx = j + (int)k;
            int tmp = cur;
            cur = data[idx];
            data[i] = cur;
            data[idx] = tmp;
            j = idx + 1;
        }
    }
}
