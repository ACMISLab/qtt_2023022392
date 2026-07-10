/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6178
 * Dataset record id: teacher::codenet_9ef5e8556fa187f2_simple_seed::whitelist_strict_v1
 * sample_id: codenet_9ef5e8556fa187f2_simple_seed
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
void format(unsigned char *memo, int max_a, int max_b) {
    for (int i = 0; i < max_a; ++i) {
        for (int j = 0; j < max_b; ++j) {
            memo[i * max_b + j] = (i == 0 || j == 0) ? 1u : 0u;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void format(unsigned char *memo, int max_a, int max_b) {
    if (max_a <= 0 || max_b <= 0) return;

    size_t row_bytes = (size_t)max_b;
    size_t total = (size_t)max_a * row_bytes;
    uint8_t *p = (uint8_t *)memo;

    size_t off = 0;
    while (off < total) {
        size_t vl = __riscv_vsetvl_e8m8(total - off);
        vuint8m8_t vz = __riscv_vmv_v_x_u8m8(0, vl);
        __riscv_vse8_v_u8m8(p + off, vz, vl);
        off += vl;
    }

    off = 0;
    while (off < row_bytes) {
        size_t vl = __riscv_vsetvl_e8m8(row_bytes - off);
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vse8_v_u8m8(p + off, vone, vl);
        off += vl;
    }

    size_t done = 0;
    while (done < (size_t)max_a) {
        size_t vl = __riscv_vsetvl_e8m8((size_t)max_a - done);
        vuint8m8_t vone = __riscv_vmv_v_x_u8m8(1, vl);
        __riscv_vsse8_v_u8m8(p + done * row_bytes, (ptrdiff_t)row_bytes, vone, vl);
        done += vl;
    }
}
