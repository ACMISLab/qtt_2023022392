/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4431
 * Dataset record id: teacher::codenet_ab800a6eb702cd7e_simple_seed::grounded_direct_v1
 * sample_id: codenet_ab800a6eb702cd7e_simple_seed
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
int simple_seed(const char *t, int n, const char x[4]) {
    int tt = 1;
    for (int i = 0; i < n; i++) {
        int f = -1;
        for (int j = 0; j < 4; j++) {
            if (t[i] == x[j]) {
                f = j;
                break;
            }
        }
        if (f == -1) {
            tt = t[i] - '0';
        }
    }
    return tt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed(const char *t, int n, const char x[4])
{
    if (n <= 0) {
        return 1;
    }

    const unsigned char x0 = (unsigned char)x[0];
    const unsigned char x1 = (unsigned char)x[1];
    const unsigned char x2 = (unsigned char)x[2];
    const unsigned char x3 = (unsigned char)x[3];

    size_t i = (size_t)n;
    while (i) {
        size_t vl = __riscv_vsetvl_e8m1(i);
        i -= vl;

        const unsigned char *tp = (const unsigned char *)(t + i);
        vuint8m1_t vt = __riscv_vle8_v_u8m1(tp, vl);

        vbool8_t m0 = __riscv_vmseq_vx_u8m1_b8(vt, x0, vl);
        vbool8_t m1 = __riscv_vmseq_vx_u8m1_b8(vt, x1, vl);
        vbool8_t m2 = __riscv_vmseq_vx_u8m1_b8(vt, x2, vl);
        vbool8_t m3 = __riscv_vmseq_vx_u8m1_b8(vt, x3, vl);
        vbool8_t mm = __riscv_vmor_mm_b8(__riscv_vmor_mm_b8(m0, m1, vl), __riscv_vmor_mm_b8(m2, m3, vl), vl);
        vbool8_t notm = __riscv_vmnot_m_b8(mm, vl);

        vuint8m1_t uidx = __riscv_vid_v_u8m1(vl);
        vint8m1_t idx = __riscv_vreinterpret_v_u8m1_i8m1(uidx);
        const vint8m1_t vminus1 = __riscv_vmv_v_x_i8m1(-1, vl);
        vint8m1_t sel = __riscv_vmerge_vvm_i8m1(vminus1, idx, notm, vl);
        vint8m1_t red = __riscv_vredmax_vs_i8m1_i8m1(sel, vminus1, vl);
        int last = __riscv_vmv_x_s_i8m1_i8(red);

        if (last >= 0) {
            vuint8m1_t vch = __riscv_vslidedown_vx_u8m1(vt, (size_t)last, vl);
            char ch = (char)__riscv_vmv_x_s_u8m1_u8(vch);
            return (int)ch - (int)'0';
        }
    }

    return 1;
}
