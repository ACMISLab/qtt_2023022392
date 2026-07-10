/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2553
 * Dataset record id: teacher::codenet_5c0c1669a8bbbd78_simple_seed::grounded_direct_v1
 * sample_id: codenet_5c0c1669a8bbbd78_simple_seed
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
int build_mcxi(const char *s1, char *ans) {
    const char *s2 = "mcxi";
    int i, k = 0;

    for (i = 0; i < 4; ++i) {
        ans[2 * i] = s1[i];
        ans[2 * i + 1] = s2[i];
    }

    for (i = 0; i < 8; ++i) {
        if ((i & 1) == 0) {
            if (ans[i] != '0' && ans[i] != '1') {
                ans[k++] = ans[i];
            }
        } else if (s1[i >> 1] != '0') {
            ans[k++] = ans[i];
        }
    }

    ans[k] = '\0';
    return k;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_mcxi(const char *s1, char *ans)
{
    uint8_t tmp[8];
    uint8_t ddup[8];

    uint8_t d0 = (uint8_t)s1[0];
    uint8_t d1 = (uint8_t)s1[1];
    uint8_t d2 = (uint8_t)s1[2];
    uint8_t d3 = (uint8_t)s1[3];

    tmp[0] = d0;
    tmp[1] = (uint8_t)'m';
    tmp[2] = d1;
    tmp[3] = (uint8_t)'c';
    tmp[4] = d2;
    tmp[5] = (uint8_t)'x';
    tmp[6] = d3;
    tmp[7] = (uint8_t)'i';

    ddup[0] = d0;
    ddup[1] = d0;
    ddup[2] = d1;
    ddup[3] = d1;
    ddup[4] = d2;
    ddup[5] = d2;
    ddup[6] = d3;
    ddup[7] = d3;

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vtmp = __riscv_vle8_v_u8m1(tmp, vl);
    vuint8m1_t vdig = __riscv_vle8_v_u8m1(ddup, vl);

    vbool8_t not0 = __riscv_vmsne_vx_u8m1_b8(vdig, (uint8_t)'0', vl);
    vbool8_t not1 = __riscv_vmsne_vx_u8m1_b8(vdig, (uint8_t)'1', vl);

    vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
    vuint8m1_t vodd = __riscv_vand_vx_u8m1(vid, 1, vl);
    vbool8_t modd = __riscv_vmsne_vx_u8m1_b8(vodd, 0, vl);

    vbool8_t mkeep2 = __riscv_vmor_mm_b8(modd, not1, vl);
    vbool8_t mkeep = __riscv_vmand_mm_b8(not0, mkeep2, vl);

    vuint8m1_t vout = __riscv_vcompress_vm_u8m1(vtmp, mkeep, vl);
    size_t k = __riscv_vcpop_m_b8(mkeep, vl);
    __riscv_vse8_v_u8m1((uint8_t *)ans, vout, k);
    ans[k] = '\0';
    return (int)k;
}
