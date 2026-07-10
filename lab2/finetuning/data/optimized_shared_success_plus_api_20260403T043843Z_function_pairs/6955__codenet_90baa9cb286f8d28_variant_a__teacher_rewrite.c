/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6955
 * Dataset record id: teacher::codenet_90baa9cb286f8d28_variant_a::grounded_direct_v1
 * sample_id: codenet_90baa9cb286f8d28_variant_a
 * split: val
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_retry_fission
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
int numberOfBeams(char **bank, int bankSize) {
    int prevRowDevices = 0;
    int result = 0;
    for (int i = 0; i < bankSize; i++) {
        char *row = bank[i];
        int devices = 0;
        for (int j = 0; row[j] != '\0'; j++) {
            if (row[j] == '1') {
                devices++;
            }
        }
        if (devices == 0) {
            continue;
        }
        result += prevRowDevices * devices;
        prevRowDevices = devices;
    }
    return result;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int numberOfBeams(char **bank, int bankSize)
{
    int prevRowDevices = 0;
    int result = 0;

    const size_t vlmax = __riscv_vsetvlmax_e8m1();
    const vuint64m8_t vid = __riscv_vid_v_u64m8(vlmax);

    for (int i = 0; i < bankSize; ++i) {
        const uint8_t *row = (const uint8_t *)bank[i];

        size_t len = 0;
        while (row[len] != 0) {
            ++len;
        }

        if (len == 0) {
            continue;
        }

        vint32m4_t vacc = __riscv_vmv_v_x_i32m4(0, vlmax);

        for (size_t j = 0; j < len; j += vlmax) {
            const size_t rem = len - j;
            const vbool8_t active = __riscv_vmsltu_vx_u64m8_b8(vid, (uint64_t)rem, vlmax);

            const vuint8m1_t vbytes = __riscv_vle8_v_u8m1_m(active, row + j, vlmax);

            vbool8_t is_one = __riscv_vmseq_vx_u8m1_b8(vbytes, (uint8_t)'1', vlmax);
            is_one = __riscv_vmand_mm_b8(is_one, active, vlmax);

            vacc = __riscv_vadd_vx_i32m4_m(is_one, vacc, 1, vlmax);
        }

        const vint32m1_t vsum =
            __riscv_vredsum_vs_i32m4_i32m1(vacc, __riscv_vmv_v_x_i32m1(0, vlmax), vlmax);
        const int devices = (int)__riscv_vmv_x_s_i32m1_i32(vsum);

        if (devices == 0) {
            continue;
        }
        result += prevRowDevices * devices;
        prevRowDevices = devices;
    }

    return result;
}
