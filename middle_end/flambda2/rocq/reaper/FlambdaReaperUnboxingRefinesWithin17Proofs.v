(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin17Spec.v.

   [ret_tables_core_wk] is
   FlambdaReaperUnboxingRefinesWithin16Proofs.ret_tables_core with the
   code of the two rebuilt units shown to have no free continuation
   (FlambdaReaperUnboxingRefinesWithin17ClosedProofs.first_rebuild_kclosed,
   [second_rebuild_kclosed]), the runs from the handler of the return
   continuation related with that
   (FlambdaReaperUnboxingRefinesWithin17UnderProofs.run_pred_under_k),
   and refinement of the unit by the second rebuilt unit up to
   observation drawn from that of the unit by the first rebuilt unit and
   the exits of the unit
   (FlambdaReaperUnboxingRefinesWithin17UnderProofs.refines_observably_of_under,
   FlambdaWellKindedSpec.well_kinded_unit_exits_statement). The statements
   then follow as those of FlambdaReaperUnboxingRefinesWithin16Proofs.v
   do, with the refinement of the unit by the first rebuilt unit
   (FlambdaReaperCallingConventionsProofs.rebuild_cc_refines_observably_local)
   given as a premise, and the code of the unit closed by
   [well_formed_unit]. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs FlambdaReaperLeast
  FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs
  FlambdaReaperUnboxingRefinesOverSpec
  FlambdaReaperUnboxingRefinesOver1Spec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesReachProofs
  FlambdaReaperUnboxingRefinesReach2Proofs
  FlambdaReaperUnboxingRefinesOver2Proofs
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperPartialGroupsProofs
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaWellKindedSpec FlambdaWellKindedProofs
  FlambdaReaperUnboxingRefinesWithin16Spec
  FlambdaReaperUnboxingRefinesWithin16ExtProofs
  FlambdaReaperUnboxingRefinesWithin16UnderProofs
  FlambdaReaperUnboxingRefinesWithin16UcProofs
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin14Spec
  FlambdaReaperUnboxingRefinesWithin17Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperLeastProofs FlambdaReaperUnboxingRefinesWithin14Proofs
  FlambdaReaperUnboxingRefinesWithin15Proofs
  FlambdaReaperUnboxingRefinesWithin16Proofs
  FlambdaReaperUnboxingRefinesWithin17UnderProofs
  FlambdaReaperUnboxingRefinesWithin17ClosedProofs.
Import ListNotations.

Import FlambdaReaperFlowProofs.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W16P.
  Import FlambdaReaperUnboxingRefinesWithin16Proofs.
  Abbreviation exists_plain2 := exists_plain2 (only parsing).
  Abbreviation ret_conts_rel := ret_conts_rel (only parsing).
End W16P.
Module W17U.
  Import FlambdaReaperUnboxingRefinesWithin17UnderProofs.
  Abbreviation run_pred_under_k := run_pred_under_k (only parsing).
  Abbreviation kstate_under_flow_ok := kstate_under_flow_ok (only parsing).
  Abbreviation kstate_under_over_ok := kstate_under_over_ok (only parsing).
  Abbreviation kstate_under_rem_ok := kstate_under_rem_ok (only parsing).
  Abbreviation refines_observably_of_under :=
    refines_observably_of_under (only parsing).
  Abbreviation refines_of_under_k := refines_of_under_k (only parsing).
End W17U.
Module W17C.
  Import FlambdaReaperUnboxingRefinesWithin17ClosedProofs.
  Abbreviation first_rebuild_kclosed := first_rebuild_kclosed (only parsing).
  Abbreviation second_rebuild_kclosed :=
    second_rebuild_kclosed (only parsing).
End W17C.
Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End UE.

(* The code of a well-formed unit is closed. *)
Lemma well_formed_code_closed (u : unit_interface) (e : expr) :
  well_formed_unit u e = true -> code_closed e = true.
Proof.
  unfold well_formed_unit. rewrite !andb_true_iff. tauto.
Qed.

(* The flow of the first rebuilt unit, read off its own analysis, holds
   at each call of its run on its own, as in
   FlambdaReaperUnboxingRefinesReach3Proofs.v. *)
Lemma first_flow2_ok (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e1 : expr)
    (T1 : tables) :
  is_local_slots_only is_local ->
  in_heap_fragment e1 = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e1))
    (solution_of_tables T1) ->
  local_reads_used is_local (graph_of_facts (traverse_unit flag u e1))
    (solution_of_tables T1) ->
  ∀ (n : nat) (s : state),
    run n (alone e1) = Step s ->
    FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok
      (fun b f id => flow_reach2 (traverse_unit flag u e1) T1 b f id = true)
      s.
Proof.
  intros Hslots Hfrag1 Hc1 Hlr1 n s Hrun ap f v id slots0 _ _ Hf.
  set (F1 := traverse_unit flag u e1) in *.
  destruct (run_flows_called2 flag is_local u e1 T1 n Hslots Hfrag1 Hc1
              Hlr1)
    as (located & cds & Hcds & Hnd & Hflows).
  fold F1 in Hcds, Hflows. unfold alone in Hrun. rewrite Hrun in Hflows.
  destruct Hflows as ((Hvars & _ & Hst & _) & Hchains & Hpa).
  assert (Hclosure :
    ∀ (v0 : value) (id0 : code_id) (slots1 : list (value_slot * value)),
      lookup f (state_vars s) = Some v0 ->
      closure_of (state_statics s) v0 = Some (id0, slots1) ->
      flow_reach F1 T1 f id0 = true)
    by (intros v0 id0 slots1 Hf0 Hclo0;
        exact (closure_reach F1 T1 cds (unit_kept e1) located
                 (state_vars s) (state_statics s) f v0 id0 slots1 Hcds
                 Hvars Hst Hf0 Hclo0)).
  split; intros Hclo; cbn [flow_reach2].
  - exact (Hclosure v id slots0 Hf Hclo).
  - destruct v as [c | code vs0 | slot decls vs | sym | tag fields
                   | elements | contents | l | cl applied aa];
      try (unfold flow_reach_u; rewrite (Hclosure _ id slots0 Hf Hclo);
           reflexivity).
    exact (partial_reach is_local F1 T1 cds (unit_kept e1) located
             (state_statics s) f cl applied aa id slots0 Hc1 Hcds Hnd Hst
             Hchains (Hpa f _ Hf) (Hvars f _ Hf) Hclo).
Qed.

(* The statement up to observation, from the fragment of
   FlambdaReaperUnboxingRefinesNeverSpec.v with a flow [rch] that holds at
   each call of the run of the first rebuilt unit on its own, with the
   tables of the first rebuilt unit closed and reading only fields with a
   use, as rules. *)
Lemma ret_tables_core_wk_g (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds)
    (rch : bool -> variable -> code_id -> bool) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr rch
    (over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    [] [(unit_return u, (exn_pdescs, true))] e
  = true ->
  (∀ (n : nat) (s : state),
     run n (alone (first_rebuild flag u e T cannot_change pdc)) = Step s ->
     FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok
       (fun b f id => rch b f id = true) s) ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Hfl0 Huses Hret Hcheck Hcode
    Hobs Hwk.
  pose proof (W17C.first_rebuild_kclosed flag u e T cannot_change pdc Hcode)
    as Hcode1.
  pose proof (W17C.second_rebuild_kclosed (traverse_unit flag u e) T
                cannot_change (unit_code_deps flag u e) dominated to_unbox pdc
                e Hcode)
    as Hcode2.
  unfold first_rebuild in *.
  set (e1 := rebuild_unit_cc_from_tables (traverse_unit flag u e) T
               cannot_change (unit_code_deps flag u e) pdc e) in *.
  set (F1 := traverse_unit flag u e1) in *.
  set (r := unit_return u) in *.
  destruct (ret_uc flag is_local u e T cannot_change dominated to_unbox pdc
              nr _ _ _ Hslots Hfrag Hclosed Hn Huses Hcheck)
    as (dead & CS & NR & _ & Hdistinct & Huc).
  fold r in Huc.
  assert (Hext : env_ext r empty_unbox_env (ret_unbox_env r)).
  { split; [ reflexivity | split; [ reflexivity | ] ].
    intros k. cbn [ret_unbox_env ue_decisions empty_unbox_env].
    rewrite lookup_cons. destruct (Pos.eqb k r) eqn:Hk.
    - right. apply Pos.eqb_eq in Hk. split; [ exact Hk | ].
      split; reflexivity.
    - left. reflexivity. }
  rewrite (proj1 (rebuild_u_ext _ _ _ _ _ _ _ _ _ _ _ r) e _ _ Hext Hret)
    in Huc.
  set (RCH := fun b f id => rch b f id = true) in *.
  set (OV := fun id => over_reach F1 T1 id = true) in *.
  set (REM := fun id => rem_reach F1 T1 id = true) in *.
  assert (Hov0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_over_ok OV s).
  { intros n s Hrun.
    pose proof (run_over_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hover.
    fold F1 in Hover. unfold alone in Hrun. rewrite Hrun in Hover.
    exact (step_over_ok_mono _ _ s (over_used_reach F1 T1) Hover). }
  assert (Hrm0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_rem_ok REM s).
  { intros n s Hrun.
    pose proof (run_rem_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hrem.
    fold F1 in Hrem. unfold alone in Hrun. rewrite Hrun in Hrem.
    exact (step_rem_ok_mono _ _ s (rem_used_reach F1 T1) Hrem). }
  destruct (W16P.exists_plain2
              (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                      to_unbox e)) dead)
    as (x & Hx).
  assert (Hfl : flow_run RCH (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_flow_ok r x RCH) _
              Hfl0).
    intros s1 Hs1 _ ap f v id slots0 Hap. rewrite Hs1 in Hap.
    discriminate Hap. }
  assert (Hov : over_run OV (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_over_ok r x OV) _
              Hov0).
    intros s1 Hs1 Hc. unfold step_over_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hrm : rem_run REM (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_rem_ok r x REM) _
              Hrm0).
    intros s1 Hs1 Hc. unfold step_rem_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hpa : conts_values_all
                  (FlambdaReaperPartialGroupsProofs.pa_ok empty_static_env)
                  (ret_base r x)).
  { cbn. split; [ split; [ constructor | exact I ] | exact I ]. }
  assert (He2 :
    rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
      (unit_code_deps flag u e) dominated to_unbox pdc e
    = rebuild_expr_u true (traverse_unit flag u e) (solution_of_tables T)
        (fun n => mem_node n cannot_change) (unit_code_deps flag u e) pdc
        (static_names code_ids_bound e) (bound_code_metadata e)
        (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        (snd (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        [] None empty_unbox_env e).
  { unfold rebuild_unit_unbox_fixed, rebuild_unit_unbox_repr_fixed,
      rebuild_unit_unbox_repr_mode.
    destruct (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e).
    reflexivity. }
  rewrite He2.
  refine (W17U.refines_observably_of_under r x e e1 _ Hcode1 _ Hobs _
            (uc_refines_base _ Hdistinct dead CS NR RCH OV REM _ _ e1 _ Huc
               (W16P.ret_conts_rel _ dead CS NR RCH OV REM r x Hx) Hpa Hfl
               Hov Hrm)).
  - rewrite <- He2. exact Hcode2.
  - intros n vs hp rd Hrun.
    destruct (well_kinded_unit_exits slots r (unit_exn u) e n r vs hp rd Hwk
                Hrun)
      as (_ & v & Hv & Hk).
    exists v. split; [ exact Hv | exact Hk ].
Qed.

Lemma ret_tables_core_wk (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr
    (flow_reach2
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    [] [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses Hret Hcheck Hcode Hobs
    Hwk.
  exact (ret_tables_core_wk_g flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots _ Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn
           (first_flow2_ok flag is_local u _ T1 Hslots Hfrag1 Hc1 Hlr1) Huses
           Hret Hcheck Hcode Hobs Hwk).
Qed.
(* The statement up to observation from the walk of the class with a flow
   [reach] of the unit that takes in, at the variables of the unit with a
   use and at its code, a flow [rch] that holds at each call of the run of
   the first rebuilt unit on its own. *)
Lemma ret_tables_flow3_wk_g (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds)
    (rch reach : bool -> variable -> code_id -> bool) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_f3 (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr reach (over_reach (traverse_unit flag u e) T)
    (rem_reach (traverse_unit flag u e) T) []
    [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  (∀ (b : bool) (f : variable) (id : code_id),
     f ∈ variables_of e ->
     is_var_used (solution_of_tables T) f Value = true ->
     id ∈ map fst (bound_code_metadata e) ->
     rch b f id = true -> reach b f id = true) ->
  (∀ id : code_id,
     id ∈ map fst (bound_code_metadata e) ->
     over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1
       id
     = true ->
     over_reach (traverse_unit flag u e) T id = true) ->
  (∀ id : code_id,
     id ∈ map fst (bound_code_metadata e) ->
     rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1
       id
     = true ->
     rem_reach (traverse_unit flag u e) T id = true) ->
  (∀ (n : nat) (s : state),
     run n (alone (first_rebuild flag u e T cannot_change pdc)) = Step s ->
     FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok
       (fun b f id => rch b f id = true) s) ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Huses Hret Hr Ho Hm Hfl
    Hcheck Hcode Hobs Hwk.
  pose proof (proj1 (calls_mono_f3 _ _ _ _ _ _ _ nr _ _ _ _ _ _ _ Hr Ho Hm)
                e _ _ (incl_refl _) Hcalls) as Hcalls1.
  pose proof (proj1 (calls_in_never _ _ _ _ _ _ _ _ _ _ _) e _ _ Hcalls1)
    as Hn.
  exact (ret_tables_core_wk_g flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots rch Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn
           Hfl Huses Hret Hcheck Hcode Hobs Hwk).
Qed.

(* The same for the fragment of FlambdaReaperUnboxingRefinesNeverSpec.v. *)
Lemma ret_tables_never_wk_g (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds)
    (rch reach : bool -> variable -> code_id -> bool) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr reach (over_reach (traverse_unit flag u e) T)
    (rem_reach (traverse_unit flag u e) T) []
    [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  (∀ (b : bool) (f : variable) (id : code_id),
     f ∈ variables_of e ->
     is_var_used (solution_of_tables T) f Value = true ->
     id ∈ map fst (bound_code_metadata e) ->
     rch b f id = true -> reach b f id = true) ->
  (∀ id : code_id,
     id ∈ map fst (bound_code_metadata e) ->
     over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1
       id
     = true ->
     over_reach (traverse_unit flag u e) T id = true) ->
  (∀ id : code_id,
     id ∈ map fst (bound_code_metadata e) ->
     rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1
       id
     = true ->
     rem_reach (traverse_unit flag u e) T id = true) ->
  (∀ (n : nat) (s : state),
     run n (alone (first_rebuild flag u e T cannot_change pdc)) = Step s ->
     FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok
       (fun b f id => rch b f id = true) s) ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Huses Hret Hr Ho Hm Hfl
    Hcheck Hcode Hobs Hwk.
  pose proof (proj1 (calls_mono_n _ _ _ _ _ _ _ nr _ _ _ _ _ _ _ Hr Ho Hm)
                e _ _ (incl_refl _) Hcalls) as Hn.
  exact (ret_tables_core_wk_g flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots rch Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn
           Hfl Huses Hret Hcheck Hcode Hobs Hwk).
Qed.

(* The statement up to observation, with the tables of the first rebuilt
   unit closed and reading only fields with a use, as rules. *)
Lemma ret_tables_flow3_wk (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  used_reach_covered (traverse_unit flag u e) T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1 e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Hcov Hcheck Hcode Hobs
    Hwk.
  unfold calls_unboxing_unit_flow3_ret_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  destruct (covered_parts _ _ _ _ e Hcov) as (Hr & Ho & Hm).
  exact (ret_tables_flow3_wk_g flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots _ _ Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls Huses Hret Hr Ho Hm
           (first_flow2_ok flag is_local u _ T1 Hslots Hfrag1 Hc1 Hlr1)
           Hcheck Hcode Hobs Hwk).
Qed.

(* The same for the fragment of FlambdaReaperUnboxingRefinesNeverSpec.v. *)
Lemma ret_tables_never_wk (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_unboxing_unit_never_ret_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  used_reach_covered (traverse_unit flag u e) T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1 e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  program_refines_observably e (first_rebuild flag u e T cannot_change pdc) ->
  well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
  program_refines_observably e
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Hcov Hcheck Hcode Hobs
    Hwk.
  unfold calls_unboxing_unit_never_ret_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  destruct (covered_parts _ _ _ _ e Hcov) as (Hr & Ho & Hm).
  exact (ret_tables_never_wk_g flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots _ _ Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls Huses Hret Hr Ho Hm
           (first_flow2_ok flag is_local u _ T1 Hslots Hfrag1 Hc1 Hlr1)
           Hcheck Hcode Hobs Hwk).
Qed.


(* The statement on the rebuilt units, from the fragment of
   FlambdaReaperUnboxingRefinesNeverSpec.v with the flow of the first
   rebuilt unit, with the code of the unit closed. *)
Lemma ret_tables_core_kc (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_expr_n (traverse_unit flag u e) (solution_of_tables T)
    (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
    (static_names code_ids_bound e) (bound_code_metadata e)
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
    nr
    (flow_reach2
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (over_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    (rem_reach
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
       T1)
    [] [(unit_return u, (exn_pdescs, true))] e
  = true ->
  check_unboxed_uses (traverse_unit flag u e) T
    (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated to_unbox
            e))
  = true ->
  returns_values_to (unit_return u) e = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u)
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  program_refines (first_rebuild flag u e T cannot_change pdc)
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses Hret Hcheck Hcode Hwk.
  pose proof (W17C.first_rebuild_kclosed flag u e T cannot_change pdc Hcode)
    as Hcode1.
  pose proof (W17C.second_rebuild_kclosed (traverse_unit flag u e) T
                cannot_change (unit_code_deps flag u e) dominated to_unbox pdc
                e Hcode)
    as Hcode2.
  unfold first_rebuild in *.
  set (e1 := rebuild_unit_cc_from_tables (traverse_unit flag u e) T
               cannot_change (unit_code_deps flag u e) pdc e) in *.
  set (F1 := traverse_unit flag u e1) in *.
  set (r := unit_return u) in *.
  destruct (ret_uc flag is_local u e T cannot_change dominated to_unbox pdc
              nr _ _ _ Hslots Hfrag Hclosed Hn Huses Hcheck)
    as (dead & CS & NR & _ & Hdistinct & Huc).
  fold r in Huc.
  assert (Hext : env_ext r empty_unbox_env (ret_unbox_env r)).
  { split; [ reflexivity | split; [ reflexivity | ] ].
    intros k. cbn [ret_unbox_env ue_decisions empty_unbox_env].
    rewrite lookup_cons. destruct (Pos.eqb k r) eqn:Hk.
    - right. apply Pos.eqb_eq in Hk. split; [ exact Hk | ].
      split; reflexivity.
    - left. reflexivity. }
  rewrite (proj1 (rebuild_u_ext _ _ _ _ _ _ _ _ _ _ _ r) e _ _ Hext Hret)
    in Huc.
  set (RCH := fun b f id => flow_reach2 F1 T1 b f id = true) in *.
  set (OV := fun id => over_reach F1 T1 id = true) in *.
  set (REM := fun id => rem_reach F1 T1 id = true) in *.
  (* The run of the first rebuilt unit on its own, as in
     FlambdaReaperUnboxingRefinesReach3Proofs.v. *)
  assert (Hfl0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s ->
            FlambdaReaperUnboxingRefinesCallsSimProofs.flow_ok RCH s).
  { intros n s Hrun ap f v id slots0 _ _ Hf.
    destruct (run_flows_called2 flag is_local u e1 T1 n Hslots Hfrag1 Hc1
                Hlr1)
      as (located & cds & Hcds & Hnd & Hflows).
    fold F1 in Hcds, Hflows. unfold alone in Hrun. rewrite Hrun in Hflows.
    destruct Hflows as ((Hvars & _ & Hst & _) & Hchains & Hpa).
    assert (Hclosure :
      ∀ (v0 : value) (id0 : code_id) (slots1 : list (value_slot * value)),
        lookup f (state_vars s) = Some v0 ->
        closure_of (state_statics s) v0 = Some (id0, slots1) ->
        flow_reach F1 T1 f id0 = true)
      by (intros v0 id0 slots1 Hf0 Hclo0;
          exact (closure_reach F1 T1 cds (unit_kept e1) located
                   (state_vars s) (state_statics s) f v0 id0 slots1 Hcds
                   Hvars Hst Hf0 Hclo0)).
    split; intros Hclo; unfold RCH; cbn [flow_reach2].
    + exact (Hclosure v id slots0 Hf Hclo).
    + destruct v as [c | code vs0 | slot decls vs | sym | tag fields
                     | elements | contents | l | cl applied aa];
        try (unfold flow_reach_u; rewrite (Hclosure _ id slots0 Hf Hclo);
             reflexivity).
      exact (partial_reach is_local F1 T1 cds (unit_kept e1) located
               (state_statics s) f cl applied aa id slots0 Hc1 Hcds Hnd Hst
               Hchains (Hpa f _ Hf) (Hvars f _ Hf) Hclo). }
  assert (Hov0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_over_ok OV s).
  { intros n s Hrun.
    pose proof (run_over_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hover.
    fold F1 in Hover. unfold alone in Hrun. rewrite Hrun in Hover.
    exact (step_over_ok_mono _ _ s (over_used_reach F1 T1) Hover). }
  assert (Hrm0 : ∀ (n : nat) (s : state),
            run n (alone e1) = Step s -> step_rem_ok REM s).
  { intros n s Hrun.
    pose proof (run_rem_used flag is_local u e1 T1 n Hslots Hfrag1 Hc1 Hlr1)
      as Hrem.
    fold F1 in Hrem. unfold alone in Hrun. rewrite Hrun in Hrem.
    exact (step_rem_ok_mono _ _ s (rem_used_reach F1 T1) Hrem). }
  destruct (W16P.exists_plain2
              (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                      to_unbox e)) dead)
    as (x & Hx).
  assert (Hfl : flow_run RCH (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_flow_ok r x RCH) _
              Hfl0).
    intros s1 Hs1 _ ap f v id slots0 Hap. rewrite Hs1 in Hap.
    discriminate Hap. }
  assert (Hov : over_run OV (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_over_ok r x OV) _
              Hov0).
    intros s1 Hs1 Hc. unfold step_over_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hrm : rem_run REM (under r x e1)).
  { refine (W17U.run_pred_under_k r x _ e1 Hcode1
              (W17U.kstate_under_rem_ok r x REM) _
              Hrm0).
    intros s1 Hs1 Hc. unfold step_rem_ok. rewrite Hs1, Hc.
    intros vs _. exact I. }
  assert (Hpa : conts_values_all
                  (FlambdaReaperPartialGroupsProofs.pa_ok empty_static_env)
                  (ret_base r x)).
  { cbn. split; [ split; [ constructor | exact I ] | exact I ]. }
  assert (He2 :
    rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
      (unit_code_deps flag u e) dominated to_unbox pdc e
    = rebuild_expr_u true (traverse_unit flag u e) (solution_of_tables T)
        (fun n => mem_node n cannot_change) (unit_code_deps flag u e) pdc
        (static_names code_ids_bound e) (bound_code_metadata e)
        (fst (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        (snd (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e))
        [] None empty_unbox_env e).
  { unfold rebuild_unit_unbox_fixed, rebuild_unit_unbox_repr_fixed,
      rebuild_unit_unbox_repr_mode.
    destruct (unit_unboxed_fields (traverse_unit flag u e) T dominated
                to_unbox e).
    reflexivity. }
  rewrite He2.
  refine (W17U.refines_of_under_k r x e1 _ Hcode1 _ _
            (uc_refines_base _ Hdistinct dead CS NR RCH OV REM _ _ e1 _ Huc
               (W16P.ret_conts_rel _ dead CS NR RCH OV REM r x Hx) Hpa Hfl Hov
               Hrm)).
  - rewrite <- He2. exact Hcode2.
  - intros n vs hp rd Hrun.
    destruct (well_kinded_unit_exits slots r (unit_exn u) e1 n r vs hp rd Hwk
                Hrun)
      as (_ & v & Hv & Hk).
    exists v. split; [ exact Hv | exact Hk ].
Qed.

(* The statement on the rebuilt units, with the tables of the first
   rebuilt unit closed and reading only fields with a use, as rules. *)
Lemma ret_tables_flow3_kc (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr)
    (T T1 : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node) (pdc : bool)
    (nr : code_id -> bool) (slots : slot_kinds) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  in_heap_fragment (first_rebuild flag u e T cannot_change pdc) = true ->
  closed is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  local_reads_used is_local
    (graph_of_facts
       (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)))
    (solution_of_tables T1) ->
  calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
    cannot_change (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  used_reach_covered (traverse_unit flag u e) T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc)) T1 e
  = true ->
  check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
  code_closed e = true ->
  well_kinded_unit slots (unit_return u) (unit_exn u)
    (first_rebuild flag u e T cannot_change pdc)
  = true ->
  program_refines (first_rebuild flag u e T cannot_change pdc)
    (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
       (unit_code_deps flag u e) dominated to_unbox pdc e).
Proof.
  intros Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hcalls Hcov Hcheck Hcode Hwk.
  unfold calls_unboxing_unit_flow3_ret_nr in Hcalls. cbv zeta in Hcalls.
  apply andb_true_iff in Hcalls as [Hcalls Hret].
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  destruct (covered_parts _ _ _ _ e Hcov) as (Hr & Ho & Hm).
  pose proof (proj1 (calls_mono_f3 _ _ _ _ _ _ _ nr _ _ _ _ _ _ _ Hr Ho Hm)
                e _ _ (incl_refl _) Hcalls) as Hcalls1.
  pose proof (proj1 (calls_in_never _ _ _ _ _ _ _ _ _ _ _) e _ _ Hcalls1)
    as Hn.
  exact (ret_tables_core_kc flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1 Hn Huses
           Hret Hcheck Hcode Hwk).
Qed.

(* The same for the fragment of FlambdaReaperUnboxingRefinesNeverSpec.v. *)

Theorem rebuild_unbox_unit_flow3_ret_kc_refines_cc :
  rebuild_unbox_unit_flow3_ret_kc_refines_cc_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox pdc nr slots
    Hslots Hfrag Hclosed Hfrag1 Hclosed1 Hlrs1 Hcalls Hcov Hcheck Hcode Hwk.
  exact (ret_tables_flow3_kc flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1
           (check_closed_sound is_local _ _ Hclosed1)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs1)
           Hcalls Hcov Hcheck Hcode Hwk).
Qed.

Theorem rebuild_unbox_unit_flow3_ret_wk_observably :
  rebuild_unbox_unit_flow3_ret_wk_observably_statement.
Proof.
  intros flag is_local u e T T1 cannot_change dominated to_unbox pdc nr slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1
    Hclosed1 Hlrs1 Hcalls Hcov Hcheck Hwk.
  exact (ret_tables_flow3_wk flag is_local u e T T1 cannot_change dominated
           to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1
           (check_closed_sound is_local _ _ Hclosed1)
           (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
              is_local _ _ Hlrs1)
           Hcalls Hcov Hcheck (well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed
              (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                 is_local u e T Hslots Hproj)
              Hexact Hccc Hwid)
           Hwk).
Qed.

(* ======================================================================== *)
(* The class                                                                *)
(* ======================================================================== *)

Theorem cc_positions_flow3_ret_wk_refines_observably :
  cc_positions_flow3_ret_wk_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (FlambdaReaperUnboxingRefinesWithin15Proofs.cc_positions_within
                flag is_local u e T cannot_change pdc r HL Ha Hp Hw)
    as Hpos.
  destruct (FlambdaReaperUnboxingRefinesWithin14Proofs.positions_closed
              is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (ret_tables_flow3_wk flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr slots Hslots Hfrag Hclosed Hfrag1 Hc1
           Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin14Proofs
            .positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
           Hcheck (well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem cc_positions_auto_ret_wk_refines_observably :
  cc_positions_auto_ret_wk_refines_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc nr r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Hw Hcalls Hcheck Hwk.
  exact (cc_positions_flow3_ret_wk_refines_observably Auto is_local u e T
           cannot_change dominated to_unbox pdc nr r slots Hslots Hproj Hfrag
           Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok HL
           (FlambdaReaperUnboxingRefinesWithin15Proofs
            .traverse_arguments_called (fun _ => false) u e T (proj1 HL))
           (FlambdaReaperUnboxingRefinesWithin15Proofs
            .traverse_parameters_sourced Auto (fun _ => false) u e T
              (proj1 HL))
           Hw Hcalls Hcheck Hwk).
Qed.

Theorem cc_positions_never_ret_wk_refines_observably :
  cc_positions_never_ret_wk_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r slots
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    HL Ha Hp Hw Hcalls Hcheck Hwk.
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                is_local u e T Hslots Hproj) as Hlrs.
  pose proof (FlambdaReaperUnboxingRefinesWithin15Proofs.cc_positions_within
                flag is_local u e T cannot_change pdc r HL Ha Hp Hw)
    as Hpos.
  destruct (FlambdaReaperUnboxingRefinesWithin14Proofs.positions_closed
              is_local r _ _ _ T Hpos Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (ret_tables_never_wk flag is_local u e T _ cannot_change
           dominated to_unbox pdc _ slots Hslots Hfrag Hclosed Hfrag1 Hc1
           Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin14Proofs
            .positions_used_reach_covered is_local r _ _ _ T e Hok Hpos)
           Hcheck (well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           Hwk).
Qed.

(* ======================================================================== *)
(* Examples                                                                 *)
(* ======================================================================== *)

Theorem ret_wk_examples : ret_wk_examples_statement.
Proof.
  unfold ret_wk_examples_statement.
  assert (HT : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcTrailingExample.unit_expr)
                 (RetExamples.tables CcTrailingExample.unit_expr))
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  assert (HL : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcLeadingExample.unit_expr)
                 (RetExamples.tables CcLeadingExample.unit_expr))
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split.
  - change (RetExamples.facts CcTrailingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
    refine (cc_positions_auto_ret_wk_refines_observably (fun _ => false)
              UE.interface CcTrailingExample.unit_expr
              (RetExamples.tables CcTrailingExample.unit_expr) [] [] [] true
              (fun _ => false) CcTrailingExample.shift []
              _ _ _ _ _ _ _ _ _ _ _ _ _ HT _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
  - change (RetExamples.facts CcLeadingExample.unit_expr)
      with (traverse_unit Auto UE.interface CcLeadingExample.unit_expr).
    refine (cc_positions_auto_ret_wk_refines_observably (fun _ => false)
              UE.interface CcLeadingExample.unit_expr
              (RetExamples.tables CcLeadingExample.unit_expr) [] [] [] true
              (fun _ => false) CcLeadingPositions.r []
              _ _ _ _ _ _ _ _ _ _ _ _ _ HL _ _ _ _);
      [ intros f Hf'; discriminate Hf' | left; intros f; reflexivity
      | vm_compute; reflexivity .. ].
Qed.
