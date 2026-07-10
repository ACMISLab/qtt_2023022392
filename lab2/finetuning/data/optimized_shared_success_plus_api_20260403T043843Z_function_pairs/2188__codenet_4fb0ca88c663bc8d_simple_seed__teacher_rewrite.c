/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2188
 * Dataset record id: teacher::codenet_4fb0ca88c663bc8d_simple_seed::grounded_direct_v1
 * sample_id: codenet_4fb0ca88c663bc8d_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
void serch(int *grid, int cols, int a, int b, int fixed, int f) {
    if (a > b) {
        int t = a;
        a = b;
        b = t;
    }
    int base = (f == 1) ? (fixed * cols) : fixed;
    int step = (f == 1) ? 1 : cols;
    for (int i = a; i <= b; ++i) {
        grid[base + i * step] = 0;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void serch(int *grid, int cols, int a, int b, int fixed, int f)
{
    if (a > b) {
        int t = a;
        a = b;
        b = t;
    }

    int base = (f == 1) ? (fixed * cols) : fixed;
    int step = (f == 1) ? 1 : cols;

    int count = b - a + 1;
    if (count <= 0) return;

    int32_t *g32 = (int32_t *)grid;

    if (step == 1) {
        int i = 0;
        int32_t *ptr = g32 + base + a;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(count - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            __riscv_vse32_v_i32m8(ptr + i, vz, vl);
            i += (int)vl;
        }
    } else {
        ptrdiff_t byte_stride = (ptrdiff_t)step * (ptrdiff_t)sizeof(int32_t);
        int i = 0;
        while (i < count) {
            size_t vl = __riscv_vsetvl_e32m8((size_t)(count - i));
            vint32m8_t vz = __riscv_vmv_v_x_i32m8(0, vl);
            int32_t *base_ptr = g32 + base + (a + i) * step;
            __riscv_vsse32_v_i32m8(base_ptr, byte_stride, vz, vl);
            i += (int)vl;
        }
    }
}
