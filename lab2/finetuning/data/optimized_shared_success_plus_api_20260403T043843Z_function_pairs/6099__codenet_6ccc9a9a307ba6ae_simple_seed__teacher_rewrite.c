/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6099
 * Dataset record id: teacher::codenet_6ccc9a9a307ba6ae_simple_seed::whitelist_strict_v1
 * sample_id: codenet_6ccc9a9a307ba6ae_simple_seed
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
int fill_first_n_primes(int n, int *out) {
    int cnt = 0;
    int now = 2;

    if (n <= 0 || out == 0) {
        return 0;
    }

    while (cnt != n) {
        int flag = 1;
        for (int i = 2; i * i <= now; ++i) {
            if (now % i == 0) {
                flag = 0;
                break;
            }
        }
        if (flag && now != 1) {
            out[cnt] = now;
            cnt++;
        }
        now++;
    }

    return cnt;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fill_first_n_primes(int n, int *out)
{
    if (n <= 0 || out == 0) {
        return 0;
    }

    int cnt = 0;
    out[cnt++] = 2;
    if (n == 1) {
        return 1;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m4();
    const vuint32m4_t vid = __riscv_vid_v_u32m4(vlmax);
    const vuint32m4_t vid2 = __riscv_vsll_vx_u32m4(vid, 1, vlmax);

    int now = 3;
    while (cnt < n) {
        int limit = (int)sqrt((double)now);
        vbool8_t mdiv = __riscv_vmclr_m_b8(vlmax);

        vuint32m4_t vnow = __riscv_vmv_v_x_u32m4((uint32_t)now, vlmax);
        int step = (int)(2 * (int)vlmax);
        for (int d = 3; d <= limit; d += step) {
            vuint32m4_t vdiv = __riscv_vadd_vx_u32m4(vid2, (uint32_t)d, vlmax);
            vbool8_t mvalid = __riscv_vmsleu_vx_u32m4_b8(vdiv, (uint32_t)limit, vlmax);
            vuint32m4_t vrem = __riscv_vremu_vv_u32m4(vnow, vdiv, vlmax);
            vbool8_t mzero = __riscv_vmseq_vx_u32m4_b8(vrem, 0, vlmax);
            vbool8_t mhit = __riscv_vmand_mm_b8(mvalid, mzero, vlmax);
            mdiv = __riscv_vmor_mm_b8(mdiv, mhit, vlmax);
        }

        if (__riscv_vcpop_m_b8(mdiv, vlmax) == 0) {
            out[cnt++] = now;
        }
        now += 2;
    }

    return cnt;
}
