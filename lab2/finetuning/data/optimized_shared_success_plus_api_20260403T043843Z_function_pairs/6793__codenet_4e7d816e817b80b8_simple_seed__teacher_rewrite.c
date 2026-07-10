/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6793
 * Dataset record id: teacher::codenet_4e7d816e817b80b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_4e7d816e817b80b8_simple_seed
 * split: val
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
void advance_combination(int *data, int size, int n) {
    int i, j;
    for (i = size - 1, j = 1; i >= 0; --i, ++j) {
        if (data[i] != n - j) {
            ++data[i];
            for (j = i + 1; j < size; ++j) {
                data[j] = data[j - 1] + 1;
            }
            return;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void advance_combination(int *data, int size, int n)
{
    for (int i = size - 1, j = 1; i >= 0; --i, ++j) {
        if (data[i] != n - j) {
            data[i] += 1;

            for (int k = i + 1; k < size; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(size - k));
                vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                vint32m1_t vid_i32 = __riscv_vreinterpret_v_u32m1_i32m1(vid);
                int start_val = data[i] + (k - i);
                vint32m1_t v = __riscv_vadd_vx_i32m1(vid_i32, start_val, vl);
                __riscv_vse32_v_i32m1(data + k, v, vl);
                k += (int)vl;
            }
            return;
        }
    }
}
