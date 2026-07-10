/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1117
 * Dataset record id: teacher::codenet_2791105078fbd6fd_simple_seed::grounded_direct_v1
 * sample_id: codenet_2791105078fbd6fd_simple_seed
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
void fill_array_128(char *ary, char value){
    for (int i = 0; i < 128; ++i){
        *(ary + i) = value;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fill_array_128(char *ary, char value)
{
    size_t n = 128;
    size_t i = 0;

    uintptr_t addr = (uintptr_t)ary;
    size_t head = (size_t)((4u - (addr & 3u)) & 3u);
    if (head > n) {
        head = n;
    }

    for (; i < head; ++i) {
        ary[i] = value;
    }

    size_t remaining = n - i;
    size_t words = remaining >> 2;

    int32_t b = (int32_t)(unsigned char)value;
    int32_t pattern = b | (b << 8) | (b << 16) | (b << 24);

    int32_t *p32 = (int32_t *)(ary + i);
    size_t w = 0;
    while (w < words) {
        size_t vl = __riscv_vsetvl_e32m1(words - w);
        vint32m1_t vpat = __riscv_vmv_v_x_i32m1(pattern, vl);
        __riscv_vse32_v_i32m1(p32 + w, vpat, vl);
        w += vl;
    }

    i += (words << 2);
    for (; i < n; ++i) {
        ary[i] = value;
    }
}
