/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0736
 * Dataset record id: teacher::codenet_0cecceec1a5c4b83_simple_seed::grounded_direct_v1
 * sample_id: codenet_0cecceec1a5c4b83_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int find_num_linear(const char *s, int h, int w, int sy, int sx, char num) {
    int start = sy * w + sx;
    int idx = start;
    int end = h * w;
    while (idx < end) {
        if (s[idx] == num) {
            return idx - start;
        }
        idx++;
    }
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int find_num_linear(const char *s, int h, int w, int sy, int sx, char num) {
    int start = sy * w + sx;
    int end = h * w;
    int idx = start;
    const unsigned char *p = (const unsigned char *)(s + idx);
    size_t n = (size_t)(end - idx);
    const uint8_t needle = (uint8_t)num;

    while (n > 0) {
        size_t vl = __riscv_vsetvl_e8m8(n);
        vuint8m8_t v = __riscv_vle8_v_u8m8(p, vl);
        vbool1_t m = __riscv_vmseq_vx_u8m8_b1(v, needle, vl);
        long first = __riscv_vfirst_m_b1(m, vl);
        if (first >= 0) {
            return (int)first + (idx - start);
        }
        p += vl;
        idx += (int)vl;
        n -= vl;
    }
    return -1;
}
