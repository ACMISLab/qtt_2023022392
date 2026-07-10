/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4295
 * Dataset record id: teacher::codenet_a4c656fc6417ef20_simple_seed::grounded_direct_v1
 * sample_id: codenet_a4c656fc6417ef20_simple_seed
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
int simple_seed(const char *restrict in, int n) {
    char before = 'N';
    int c = 0, r = 0;
    int index = 0;

    while (index < n && in[index++] == '0') {
    }

    int start = (index > 0) ? (index - 1) : 0;
    for (int i = start; i < n; ++i) {
        char v = in[i];
        c += (v == '0');
        r += (v != '0');
    }

    (void)before;
    return c + r;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *restrict in, int n) {
    if (n <= 0) {
        return 0;
    }

    int index = 0;
    while (index < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - index));
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(in + index), vl);
        vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)'0', vl);
        long first = __riscv_vfirst_m_b8(m, vl);
        if (first >= 0) {
            index += (int)first;
            break;
        }
        index += (int)vl;
    }

    int start = (index < n) ? index : (n - 1);
    return n - start;
}
