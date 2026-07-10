/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0992
 * Dataset record id: teacher::codenet_22af3d22efffccfa_simple_seed::grounded_direct_v1
 * sample_id: codenet_22af3d22efffccfa_simple_seed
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
int encode_mcxi(int num, char *out) {
    int pos = 0;
    int cnt = 0;
    for (int i = 1000; i > 0; i /= 10) {
        int buf = num / i;
        num %= i;
        if (buf > 1) {
            out[pos++] = (char)('0' + buf);
        }
        if (buf > 0) {
            out[pos++] = "mcxi"[cnt];
        }
        ++cnt;
    }
    out[pos] = '\0';
    return pos;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int encode_mcxi(int num, char *out)
{
    int32_t bufs32[4];
    bufs32[0] = (int32_t)(num / 1000);
    bufs32[1] = (int32_t)((num / 100) % 10);
    bufs32[2] = (int32_t)((num / 10) % 10);
    bufs32[3] = (int32_t)(num % 10);

    int32_t digit32[4];
    for (size_t idx = 0; idx < 4;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(4 - idx));
        vint32m1_t vbuf = __riscv_vle32_v_i32m1(bufs32 + idx, vl);
        vint32m1_t vdig = __riscv_vadd_vx_i32m1(vbuf, (int32_t)('0'), vl);
        __riscv_vse32_v_i32m1(digit32 + idx, vdig, vl);
        idx += vl;
    }

    int pos = 0;
    const char *sym = "mcxi";
    for (int cnt = 0; cnt < 4; ++cnt) {
        int buf = (int)bufs32[cnt];
        if (buf > 1) {
            out[pos++] = (char)digit32[cnt];
        }
        if (buf > 0) {
            out[pos++] = sym[cnt];
        }
    }
    out[pos] = '\0';
    return pos;
}
