/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3727
 * Dataset record id: teacher::codenet_8f4e60a5c100cb03_simple_seed::grounded_direct_v1
 * sample_id: codenet_8f4e60a5c100cb03_simple_seed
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
int toString(int a, char *out) {
    const char *l = "ixcm";
    int j = 0;
    for (int i = 0; i < 4; ++i) {
        int d = a % 10;
        if (d) out[j++] = l[i];
        if (d > 1) out[j++] = (char)('0' + d);
        a /= 10;
    }
    for (int left = 0, right = j - 1; left < right; ++left, --right) {
        char t = out[left];
        out[left] = out[right];
        out[right] = t;
    }
    out[j] = '\0';
    return j;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int toString(int a, char *out)
{
    const char *l = "ixcm";
    int j = 0;

    for (int i = 0; i < 4; ++i) {
        int d = a % 10;
        if (d) out[j++] = l[i];
        if (d > 1) out[j++] = (char)('0' + d);
        a /= 10;
    }

    if (j > 1) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)j);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)out, vl);
        vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
        vuint8m1_t vmax = __riscv_vmv_v_x_u8m1((uint8_t)(j - 1), vl);
        vuint8m1_t idx = __riscv_vsub_vv_u8m1(vmax, vid, vl);
        vuint8m1_t vr = __riscv_vrgather_vv_u8m1(v, idx, vl);
        __riscv_vse8_v_u8m1((uint8_t *)out, vr, vl);
    }

    out[j] = '\0';
    return j;
}
