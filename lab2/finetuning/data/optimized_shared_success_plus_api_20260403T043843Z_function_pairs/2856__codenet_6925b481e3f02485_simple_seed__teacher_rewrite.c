/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2856
 * Dataset record id: teacher::codenet_6925b481e3f02485_simple_seed::grounded_direct_v1
 * sample_id: codenet_6925b481e3f02485_simple_seed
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
char* encode(int num, const char *mcxi, char *out) {
    int i, j = 0, t, div = 1000;
    for (i = 3; i >= 0; --i) {
        t = (num / div) % 10;
        if (t > 1) {
            out[j++] = (char)('0' + t);
            out[j++] = mcxi[i];
        } else if (t == 1) {
            out[j++] = mcxi[i];
        }
        div /= 10;
    }
    out[j] = '\0';
    return out;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
char *encode(int num, const char *mcxi, char *out)
{
    int t0 = (num / 1000) % 10;
    int t1 = (num / 100) % 10;
    int t2 = (num / 10) % 10;
    int t3 = num % 10;

    uint8_t s0 = (uint8_t)mcxi[3];
    uint8_t s1 = (uint8_t)mcxi[2];
    uint8_t s2 = (uint8_t)mcxi[1];
    uint8_t s3 = (uint8_t)mcxi[0];

    uint8_t slots[8];
    uint8_t keep[8];

    slots[0] = (uint8_t)((t0 > 1) ? ((int)'0' + t0) : (int)s0);
    slots[1] = s0;
    slots[2] = (uint8_t)((t1 > 1) ? ((int)'0' + t1) : (int)s1);
    slots[3] = s1;
    slots[4] = (uint8_t)((t2 > 1) ? ((int)'0' + t2) : (int)s2);
    slots[5] = s2;
    slots[6] = (uint8_t)((t3 > 1) ? ((int)'0' + t3) : (int)s3);
    slots[7] = s3;

    keep[0] = (uint8_t)(t0 > 0);
    keep[1] = (uint8_t)(t0 > 1);
    keep[2] = (uint8_t)(t1 > 0);
    keep[3] = (uint8_t)(t1 > 1);
    keep[4] = (uint8_t)(t2 > 0);
    keep[5] = (uint8_t)(t2 > 1);
    keep[6] = (uint8_t)(t3 > 0);
    keep[7] = (uint8_t)(t3 > 1);

    size_t vl = __riscv_vsetvl_e8m1(8);
    vuint8m1_t vslots = __riscv_vle8_v_u8m1(slots, vl);
    vuint8m1_t vkeep = __riscv_vle8_v_u8m1(keep, vl);
    vbool8_t mkeep = __riscv_vmsne_vx_u8m1_b8(vkeep, (uint8_t)0, vl);
    vuint8m1_t vout = __riscv_vcompress_vm_u8m1(vslots, mkeep, vl);
    size_t k = __riscv_vcpop_m_b8(mkeep, vl);
    __riscv_vse8_v_u8m1((uint8_t *)out, vout, k);
    out[k] = '\0';
    return out;
}
