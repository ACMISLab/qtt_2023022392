/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3046
 * Dataset record id: teacher::codenet_719cdc711b7adbc6_simple_seed::grounded_direct_v1
 * sample_id: codenet_719cdc711b7adbc6_simple_seed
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
void shift_cards(int *card, const int *hozon, int c, int p) {
    for (int i = 0; i < c; ++i) {
        card[i] = card[i + p - 1];
    }
    for (int i = 0; i < p - 1; ++i) {
        card[c + i] = hozon[i];
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void shift_cards(int *card, const int *hozon, int c, int p)
{
    const int off = p - 1;

    if (off >= 0) {
        int i = 0;
        for (; i < c; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(c - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(card + off + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(card + i), v, vl);
            i += (int)vl;
        }
    } else {
        for (int i = 0; i < c; ++i) {
            card[i] = card[i + off];
        }
    }

    const int n = p - 1;
    if (n <= 0) {
        return;
    }

    const int *src = hozon;
    int *dst = card + c;
    const uintptr_t src_addr = (uintptr_t)src;
    const uintptr_t dst_addr = (uintptr_t)dst;
    const uintptr_t bytes = (uintptr_t)(unsigned int)n * (uintptr_t)sizeof(int);

    if (dst_addr > src_addr && dst_addr < src_addr + bytes) {
        for (int i = 0; i < n; ++i) {
            dst[i] = src[i];
        }
        return;
    }

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        __riscv_vse32_v_i32m1((int32_t *)(dst + i), v, vl);
        i += (int)vl;
    }
}
