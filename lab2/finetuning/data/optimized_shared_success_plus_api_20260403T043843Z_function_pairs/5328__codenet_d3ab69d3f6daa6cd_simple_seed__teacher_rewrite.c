/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5328
 * Dataset record id: teacher::codenet_d3ab69d3f6daa6cd_simple_seed::grounded_direct_v1
 * sample_id: codenet_d3ab69d3f6daa6cd_simple_seed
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
void change(char *str) {
    for (int i = 0; i <= 'z'; ++i) {
        if ((i >= '0' && i <= '9') || (i >= 'A' && i <= 'Z') || (i >= 'a' && i <= 'z')) {
            str[i] = (char)i;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void change(char *str)
{
    unsigned char *dst = (unsigned char *)str;

    {
        size_t i = (size_t)'0';
        size_t end = (size_t)'9' + 1u;
        while (i < end) {
            size_t vl = __riscv_vsetvl_e8m1(end - i);
            vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            vuint8m1_t v = __riscv_vadd_vx_u8m1(vid, (unsigned char)i, vl);
            __riscv_vse8_v_u8m1(dst + i, v, vl);
            i += vl;
        }
    }

    {
        size_t i = (size_t)'A';
        size_t end = (size_t)'Z' + 1u;
        while (i < end) {
            size_t vl = __riscv_vsetvl_e8m1(end - i);
            vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            vuint8m1_t v = __riscv_vadd_vx_u8m1(vid, (unsigned char)i, vl);
            __riscv_vse8_v_u8m1(dst + i, v, vl);
            i += vl;
        }
    }

    {
        size_t i = (size_t)'a';
        size_t end = (size_t)'z' + 1u;
        while (i < end) {
            size_t vl = __riscv_vsetvl_e8m1(end - i);
            vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
            vuint8m1_t v = __riscv_vadd_vx_u8m1(vid, (unsigned char)i, vl);
            __riscv_vse8_v_u8m1(dst + i, v, vl);
            i += vl;
        }
    }
}
