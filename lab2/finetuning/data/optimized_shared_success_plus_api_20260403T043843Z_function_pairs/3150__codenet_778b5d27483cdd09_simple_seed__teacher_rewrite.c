/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3150
 * Dataset record id: teacher::codenet_778b5d27483cdd09_simple_seed::grounded_direct_v1
 * sample_id: codenet_778b5d27483cdd09_simple_seed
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
void change(int deck[], int s, int e) {
    if (e <= 0) return;
    s %= e;
    if (s < 0) s += e;

    for (int k = 0; k < s; ++k) {
        int first = deck[0];
        for (int i = 0; i < e - 1; ++i) {
            deck[i] = deck[i + 1];
        }
        deck[e - 1] = first;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void change(int deck[], int s, int e)
{
    if (e <= 0) return;
    s %= e;
    if (s < 0) s += e;
    if (s == 0) return;

    int32_t *d = (int32_t *)(void *)deck;
    int32_t tmp[s];

    for (int i = 0; i < s; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(s - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(d + i), vl);
        __riscv_vse32_v_i32m1(tmp + i, v, vl);
        i += (int)vl;
    }

    int nmove = e - s;
    for (int i = 0; i < nmove; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(nmove - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(d + s + i), vl);
        __riscv_vse32_v_i32m1(d + i, v, vl);
        i += (int)vl;
    }

    for (int i = 0; i < s; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(s - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(tmp + i), vl);
        __riscv_vse32_v_i32m1(d + nmove + i, v, vl);
        i += (int)vl;
    }
}
