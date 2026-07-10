/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1200
 * Dataset record id: teacher::codenet_2abe41b8d19fd9f8_simple_seed::grounded_direct_v1
 * sample_id: codenet_2abe41b8d19fd9f8_simple_seed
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
void move_segment_to_front(int *a, int p, int c)
{
    for (int i = 0; i < c; ++i) {
        int t = a[p + i];
        for (int j = p + i; j > i; --j) {
            a[j] = a[j - 1];
        }
        a[i] = t;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void move_segment_to_front(int *a, int p, int c)
{
    if (c <= 0 || p <= 0) {
        return;
    }

    int i = p;
    int j = c;

    while (i != j) {
        if (i < j) {
            int x = p - i;
            int y = p + j - i;
            int len = i;

            int32_t *px = (int32_t *)(a + x);
            int32_t *py = (int32_t *)(a + y);
            for (int off = 0; off < len;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                vint32m1_t vx = __riscv_vle32_v_i32m1(px + off, vl);
                vint32m1_t vy = __riscv_vle32_v_i32m1(py + off, vl);
                __riscv_vse32_v_i32m1(px + off, vy, vl);
                __riscv_vse32_v_i32m1(py + off, vx, vl);
                off += (int)vl;
            }

            j -= i;
        } else {
            int x = p - i;
            int y = p;
            int len = j;

            int32_t *px = (int32_t *)(a + x);
            int32_t *py = (int32_t *)(a + y);
            for (int off = 0; off < len;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
                vint32m1_t vx = __riscv_vle32_v_i32m1(px + off, vl);
                vint32m1_t vy = __riscv_vle32_v_i32m1(py + off, vl);
                __riscv_vse32_v_i32m1(px + off, vy, vl);
                __riscv_vse32_v_i32m1(py + off, vx, vl);
                off += (int)vl;
            }

            i -= j;
        }
    }

    {
        int x = p - i;
        int y = p;
        int len = i;

        int32_t *px = (int32_t *)(a + x);
        int32_t *py = (int32_t *)(a + y);
        for (int off = 0; off < len;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(len - off));
            vint32m1_t vx = __riscv_vle32_v_i32m1(px + off, vl);
            vint32m1_t vy = __riscv_vle32_v_i32m1(py + off, vl);
            __riscv_vse32_v_i32m1(px + off, vy, vl);
            __riscv_vse32_v_i32m1(py + off, vx, vl);
            off += (int)vl;
        }
    }
}
