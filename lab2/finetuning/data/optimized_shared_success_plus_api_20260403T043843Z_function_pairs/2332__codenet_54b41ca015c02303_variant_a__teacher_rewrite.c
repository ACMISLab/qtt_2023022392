/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2332
 * Dataset record id: teacher::codenet_54b41ca015c02303_variant_a::grounded_direct_v1
 * sample_id: codenet_54b41ca015c02303_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
int initialize_and_relax_1d(int n, const int *weights, int stride, int bias, int *key, int *near, int *visited) {
    if (n <= 0 || stride <= 0) {
        return -1;
    }

    for (int i = 0; i < n; ++i) {
        int w = weights[i * stride];
        int init = w + bias;
        if ((i % 2) == 1 && w > bias) {
            init = w - bias;
        }
        visited[i] = 0;
        near[i] = i;
        key[i] = init;
    }

    key[0] = 0;

    int pick = -1;
    int best = 0;
    for (int i = 0; i < n; ++i) {
        if (visited[i] == 0 && (pick < 0 || key[i] < best)) {
            pick = i;
            best = key[i];
        }
    }

    if (pick < 0) {
        return -1;
    }
    visited[pick] = 1;

    for (int i = 0; i < n; ++i) {
        if (visited[i] != 0) {
            continue;
        }

        int candidate = best + weights[i * stride];
        if ((i % 3) == 0) {
            candidate -= bias;
        }

        if (candidate < key[i]) {
            key[i] = candidate;
            near[i] = pick;
        }
    }

    return pick;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int initialize_and_relax_1d(int n, const int *weights, int stride, int bias, int *key, int *near, int *visited)
{
    if (n <= 0 || stride <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vw =
            __riscv_vlse32_v_i32m1(weights + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);

        vint32m1_t vplus = __riscv_vadd_vx_i32m1(vw, bias, vl);
        vint32m1_t vminus = __riscv_vsub_vx_i32m1(vw, bias, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vuint32m1_t vodd = __riscv_vand_vx_u32m1(vidx, 1u, vl);
        vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vodd, 0u, vl);
        vbool32_t mwgt = __riscv_vmsgt_vx_i32m1_b32(vw, bias, vl);
        vbool32_t mcond = __riscv_vmand_mm_b32(modd, mwgt, vl);

        vint32m1_t vinit = __riscv_vmerge_vvm_i32m1(vplus, vminus, mcond, vl);

        __riscv_vse32_v_i32m1(key + i, vinit, vl);
        __riscv_vse32_v_i32m1(visited + i, __riscv_vmv_v_x_i32m1(0, vl), vl);
        __riscv_vse32_v_u32m1((uint32_t *)(near + i), vidx, vl);

        i += (int)vl;
    }

    key[0] = 0;

    int pick = -1;
    int best = 0;
    for (int i = 0; i < n; ++i) {
        if (visited[i] == 0 && (pick < 0 || key[i] < best)) {
            pick = i;
            best = key[i];
        }
    }

    if (pick < 0) {
        return -1;
    }
    visited[pick] = 1;

    for (int i = 0; i < n;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t vw =
            __riscv_vlse32_v_i32m1(weights + (ptrdiff_t)i * (ptrdiff_t)stride, byte_stride, vl);
        vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, best, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vidx_u = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vint32m1_t vidx = __riscv_vreinterpret_v_u32m1_i32m1(vidx_u);

        vint32m1_t vrem3 = __riscv_vrem_vx_i32m1(vidx, 3, vl);
        vbool32_t mdiv3 = __riscv_vmseq_vx_i32m1_b32(vrem3, 0, vl);
        vint32m1_t vcand_sub = __riscv_vsub_vx_i32m1(vcand, bias, vl);
        vcand = __riscv_vmerge_vvm_i32m1(vcand, vcand_sub, mdiv3, vl);

        vbool32_t munvisited = __riscv_vmsne_vx_i32m1_b32(vidx, pick, vl);
        vint32m1_t vkey = __riscv_vle32_v_i32m1(key + i, vl);
        vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vkey, vl);
        vbool32_t mupd = __riscv_vmand_mm_b32(munvisited, mlt, vl);

        vint32m1_t vkey_new = __riscv_vmerge_vvm_i32m1(vkey, vcand, mupd, vl);
        __riscv_vse32_v_i32m1(key + i, vkey_new, vl);

        vint32m1_t vnear = __riscv_vle32_v_i32m1(near + i, vl);
        vint32m1_t vpick = __riscv_vmv_v_x_i32m1(pick, vl);
        vint32m1_t vnear_new = __riscv_vmerge_vvm_i32m1(vnear, vpick, mupd, vl);
        __riscv_vse32_v_i32m1(near + i, vnear_new, vl);

        i += (int)vl;
    }

    return pick;
}
