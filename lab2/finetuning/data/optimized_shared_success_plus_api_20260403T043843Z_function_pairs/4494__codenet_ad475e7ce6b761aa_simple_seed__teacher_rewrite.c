/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4494
 * Dataset record id: teacher::codenet_ad475e7ce6b761aa_simple_seed::grounded_direct_v1
 * sample_id: codenet_ad475e7ce6b761aa_simple_seed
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
int generate_key_triplets(int n, int index, char *restrict key) {
    int total = n * 3;
    for (int t = 0; t < total; ++t) {
        key[t] = (char)('a' + index + t);
    }
    return index + total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int generate_key_triplets(int n, int index, char *restrict key)
{
    int total = n * 3;
    int t = 0;

    uint8_t base = (uint8_t)('a' + index);

    while (t < total) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(total - t));
        uint8_t start = (uint8_t)(base + (uint8_t)t);
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t vout = __riscv_vadd_vx_u8m1(vid, start, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(key + t), vout, vl);
        t += (int)vl;
    }

    return index + total;
}
