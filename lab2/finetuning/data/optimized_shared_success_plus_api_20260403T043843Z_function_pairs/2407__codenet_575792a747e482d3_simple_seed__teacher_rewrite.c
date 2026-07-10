/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2407
 * Dataset record id: teacher::codenet_575792a747e482d3_simple_seed::grounded_direct_v1
 * sample_id: codenet_575792a747e482d3_simple_seed
 * split: train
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
int is_prime(const int *arr, int idx) {
    int a = arr[idx];
    int i = 2;
    int non_prime = (a == 0) || (a == 1);
    while (i * i <= a) {
        non_prime += (a % i == 0);
        i++;
    }
    return non_prime > 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int is_prime(const int *arr, int idx)
{
    int a = arr[idx];
    if (a == 0 || a == 1) return 1;
    if (a < 0) return 0;
    if (a < 4) return 0;

    int limit = 1;
    {
        int low = 0;
        int high = 46340;
        while (low <= high) {
            int mid = low + ((high - low) >> 1);
            int64_t sq = (int64_t)mid * (int64_t)mid;
            if (sq <= (int64_t)a) {
                limit = mid;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
    }

    if (limit < 2) return 0;

    size_t vl = __riscv_vsetvl_e32m1((size_t)-1);
    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

    vuint32m1_t vacc = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vl);
    vuint32m1_t va = __riscv_vmv_v_x_u32m1((uint32_t)a, vl);

    for (int i = 2; i <= limit; i += (int)vl) {
        uint32_t remaining = (uint32_t)(limit - i + 1);
        vbool32_t mactive = __riscv_vmsltu_vx_u32m1_b32(vid, remaining, vl);

        vuint32m1_t vdiv = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vrem = __riscv_vremu_vv_u32m1(va, vdiv, vl);
        vbool32_t mz = __riscv_vmseq_vx_u32m1_b32(vrem, 0, vl);
        vbool32_t mdiv = __riscv_vmand_mm_b32(mz, mactive, vl);

        vuint32m1_t vflag = __riscv_vmerge_vxm_u32m1(vzero, 1, mdiv, vl);
        vacc = __riscv_vadd_vv_u32m1(vacc, vflag, vl);
    }

    vuint32m1_t vsum = __riscv_vredsum_vs_u32m1_u32m1(vacc, vzero, vl);
    uint32_t out = 0;
    __riscv_vse32_v_u32m1(&out, vsum, (size_t)1);

    return out > 0;
}
