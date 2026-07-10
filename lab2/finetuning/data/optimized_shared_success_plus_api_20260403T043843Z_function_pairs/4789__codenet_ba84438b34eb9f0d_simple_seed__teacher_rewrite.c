/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4789
 * Dataset record id: teacher::codenet_ba84438b34eb9f0d_simple_seed::grounded_direct_v1
 * sample_id: codenet_ba84438b34eb9f0d_simple_seed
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
int mcxi(int n, char *out) {
    const char *c = "mcxi";
    int pos = 0;
    int divisor = 1000;
    n %= 10000;
    for (int i = 0; i < 4; ++i) {
        int d = n / divisor;
        n %= divisor;
        if (d != 0) {
            if (d > 1) {
                out[pos++] = (char)('0' + d);
            }
            out[pos++] = c[i];
        }
        divisor /= 10;
    }
    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int mcxi(int n, char *out)
{
    const char *c = "mcxi";
    n %= 10000;
    int divisor = 1000;

    uint8_t buf[8];

    for (int i = 0; i < 4; ++i) {
        int d = n / divisor;
        n %= divisor;

        buf[i * 2 + 0] = (d > 1) ? (uint8_t)('0' + d) : (uint8_t)0;
        buf[i * 2 + 1] = (d != 0) ? (uint8_t)c[i] : (uint8_t)0;

        divisor /= 10;
    }

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t v = __riscv_vle8_v_u8m1(buf, vl);
    vbool8_t m = __riscv_vmsne_vx_u8m1_b8(v, (uint8_t)0, vl);

    vuint8m1_t vc = __riscv_vcompress_vm_u8m1(v, m, vl);
    size_t pos = __riscv_vcpop_m_b8(m, vl);

    if (pos) {
        size_t vl_out = __riscv_vsetvl_e8m1(pos);
        __riscv_vse8_v_u8m1((uint8_t *)out, vc, vl_out);
    }
    out[pos] = '\0';
    return (int)pos;
}
