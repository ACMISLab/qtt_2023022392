/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0807
 * Dataset record id: teacher::codenet_11a8dabb7e354261_simple_seed::grounded_direct_v1
 * sample_id: codenet_11a8dabb7e354261_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
 * profile_bucket: mat2d_int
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
int simple_seed_distance_sum(const char *field, int h, int w, int i, int j, int num) {
    int sum = 0;
    int idx = 0;
    int target = '0' + num;

    while (idx < h * w) {
        if (field[idx] == target) {
            int r = idx / w;
            int c = idx % w;
            int di = r - i;
            int dj = c - j;
            if (di < 0) di = -di;
            if (dj < 0) dj = -dj;
            sum += di + dj;
            break;
        }
        idx++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_distance_sum(const char *field, int h, int w, int i, int j, int num)
{
    int target = '0' + num;

    int hw = h * w;
    if (hw <= 0) {
        return 0;
    }

    const uint8_t *field_u8 = (const uint8_t *)field;
    size_t base = 0;
    size_t n = (size_t)hw;

    int idx = -1;
    while (base < n) {
        size_t vl = __riscv_vsetvl_e8m1(n - base);
        vuint8m1_t v = __riscv_vle8_v_u8m1(field_u8 + base, vl);
        vbool8_t m = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)target, vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            idx = (int)(base + (size_t)first);
            break;
        }
        base += vl;
    }

    if (idx < 0) {
        return 0;
    }

    int r = idx / w;
    int c = idx % w;
    int di = r - i;
    int dj = c - j;
    if (di < 0)
        di = -di;
    if (dj < 0)
        dj = -dj;
    return di + dj;
}
