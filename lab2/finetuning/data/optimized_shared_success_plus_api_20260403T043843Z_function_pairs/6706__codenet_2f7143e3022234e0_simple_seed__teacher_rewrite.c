/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6706
 * Dataset record id: teacher::codenet_2f7143e3022234e0_simple_seed::grounded_direct_v1
 * sample_id: codenet_2f7143e3022234e0_simple_seed
 * split: val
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
int is(const char *a){
    int b = -1, c = -1, d = -1, e = -1;
    for (int i = 0; a[i] != '\0'; ++i){
        char ch = a[i];
        b = (ch == 'm' && b < 0) ? i : b;
        c = (ch == 'c' && c < 0) ? i : c;
        d = (ch == 'x' && d < 0) ? i : d;
        e = (ch == 'i' && e < 0) ? i : e;
    }
    return (b == 0 && b < c && c < d && d < e) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is(const char *a)
{
    if (a[0] != 'm') {
        return 0;
    }

    size_t n = 1;
    while (a[n] != '\0') {
        ++n;
    }

    int c = -1, d = -1, e = -1;

    for (size_t i = 1; i < n; ) {
        size_t vl = __riscv_vsetvl_e8m1(n - i);
        vuint8m1_t v = __riscv_vle8_v_u8m1((const uint8_t *)(a + i), vl);

        if (c < 0) {
            vbool8_t mc = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'c', vl);
            long fc = __riscv_vfirst_m_b8(mc, vl);
            if (fc >= 0) c = (int)(i + (size_t)fc);
        }
        if (d < 0) {
            vbool8_t md = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'x', vl);
            long fd = __riscv_vfirst_m_b8(md, vl);
            if (fd >= 0) d = (int)(i + (size_t)fd);
        }
        if (e < 0) {
            vbool8_t me = __riscv_vmseq_vx_u8m1_b8(v, (uint8_t)'i', vl);
            long fe = __riscv_vfirst_m_b8(me, vl);
            if (fe >= 0) e = (int)(i + (size_t)fe);
        }

        if (c >= 0 && d >= 0 && e >= 0) {
            break;
        }

        i += vl;
    }

    return (c > 0 && c < d && d < e) ? 1 : 0;
}
