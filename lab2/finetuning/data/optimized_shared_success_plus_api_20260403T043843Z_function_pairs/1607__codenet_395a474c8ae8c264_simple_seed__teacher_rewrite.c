/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1607
 * Dataset record id: teacher::codenet_395a474c8ae8c264_simple_seed::grounded_direct_v1
 * sample_id: codenet_395a474c8ae8c264_simple_seed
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
int simple_seed_ixcm(int x, char *out) {
    int n = 0;
    for (int i = 0; x > 0 && i < 4; ++i) {
        int v = x % 10;
        if (v) {
            out[n++] = "ixcm"[i];
            if (v != 1) {
                out[n++] = (char)('0' + v);
            }
        }
        x /= 10;
    }
    for (int l = 0, r = n - 1; l < r; ++l, --r) {
        char t = out[l];
        out[l] = out[r];
        out[r] = t;
    }
    out[n] = '\0';
    return n;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_ixcm(int x, char *out)
{
    if (x <= 0) {
        out[0] = '\0';
        return 0;
    }

    uint8_t digits[4];
    for (int i = 0; i < 4; ++i) {
        digits[i] = (uint8_t)(x % 10);
        x /= 10;
    }

    const uint8_t digdup[8] = {digits[3], digits[3], digits[2], digits[2],
                               digits[1], digits[1], digits[0], digits[0]};
    static const uint8_t symdup[8] = {'m', 'm', 'c', 'c', 'x', 'x', 'i', 'i'};

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vdig = __riscv_vle8_v_u8m1(digdup, vl);

    vuint8m1_t vid = __riscv_vid_v_u8m1(vl);
    vuint8m1_t vpar = __riscv_vand_vx_u8m1(vid, 1u, vl);
    vbool8_t modd = __riscv_vmsne_vx_u8m1_b8(vpar, 0, vl);

    vbool8_t m_nonzero = __riscv_vmsne_vx_u8m1_b8(vdig, 0, vl);
    vbool8_t m_not1 = __riscv_vmsne_vx_u8m1_b8(vdig, 1, vl);

    vbool8_t meven = __riscv_vmnot_m_b8(modd, vl);
    vbool8_t m_val = __riscv_vmand_mm_b8(m_nonzero, m_not1, vl);
    m_val = __riscv_vmand_mm_b8(m_val, meven, vl);
    vbool8_t m_sym = __riscv_vmand_mm_b8(m_nonzero, modd, vl);
    vbool8_t m_keep = __riscv_vmor_mm_b8(m_val, m_sym, vl);

    size_t count = __riscv_vcpop_m_b8(m_keep, vl);
    if (count) {
        vuint8m1_t vsym = __riscv_vle8_v_u8m1(symdup, vl);
        vuint8m1_t vval = __riscv_vadd_vx_u8m1(vdig, (uint8_t)'0', vl);
        vuint8m1_t vcand = __riscv_vmerge_vvm_u8m1(vval, vsym, modd, vl);

        vuint8m1_t vpack = __riscv_vcompress_vm_u8m1(vcand, m_keep, vl);
        size_t vl_store = __riscv_vsetvl_e8m1(count);
        __riscv_vse8_v_u8m1((uint8_t *)out, vpack, vl_store);
    }

    out[count] = '\0';
    return (int)count;
}
