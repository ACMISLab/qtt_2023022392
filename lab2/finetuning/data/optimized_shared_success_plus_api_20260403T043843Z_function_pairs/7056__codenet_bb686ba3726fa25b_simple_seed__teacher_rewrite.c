/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7056
 * Dataset record id: teacher::codenet_bb686ba3726fa25b_simple_seed::grounded_direct_v1
 * sample_id: codenet_bb686ba3726fa25b_simple_seed
 * split: val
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
int simple_seed_parse_units(const char *str, const char *unit, const int *mul) {
    int i = 0;
    int count = 0;
    int ret = 0;

    while (str[i] != '\0') {
        if (str[i] >= '0' && str[i] <= '9') {
            ret += (str[i++] - '0') * mul[count++];
        } else {
            while (unit[count] != '\0' && str[i] != unit[count]) {
                count++;
            }
            if (unit[count] == '\0') {
                break;
            }
            ret += mul[count++];
            i++;
        }
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_parse_units(const char *str, const char *unit, const int *mul)
{
    int n = 0;
    while (str[n] != '\0') {
        n++;
    }
    if (n <= 0) {
        return 0;
    }

    int contrib[n];
    int t = 0;

    int i = 0;
    int count = 0;

    while (str[i] != '\0') {
        char c = str[i];
        if (c >= '0' && c <= '9') {
            contrib[t++] = (c - '0') * mul[count++];
            i++;
        } else {
            while (unit[count] != '\0' && c != unit[count]) {
                count++;
            }
            if (unit[count] == '\0') {
                break;
            }
            contrib[t++] = mul[count++];
            i++;
        }
    }

    if (t <= 0) {
        return 0;
    }

    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int j = 0; j < t; j += (int)vlmax) {
        size_t rem = (size_t)(t - j);
        if (rem > vlmax) {
            rem = vlmax;
        }
        vbool32_t mask =
            __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);
        vint32m1_t v = __riscv_vle32_v_i32m1_m(mask, contrib + j, vlmax);
        v = __riscv_vmerge_vvm_i32m1(vzero, v, mask, vlmax);
        vacc = __riscv_vadd_vv_i32m1(vacc, v, vlmax);
    }

    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
    return (int)__riscv_vmv_x_s_i32m1_i32(red);
}
