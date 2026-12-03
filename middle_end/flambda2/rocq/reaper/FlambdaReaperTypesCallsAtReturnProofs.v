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

(* Proofs of FlambdaReaperTypesCallsAtReturnSpec.v. This file needs no
   review.

   At a return of code that the run of the unit comes to, the run of the
   unit rebuilt with changes of calling convention comes to a state at the
   rebuild of that return ([cc_return_state], from the simulation of
   FlambdaReaperRebuildProofs.v as FlambdaReaperTypesCallsProofs.cc_states
   reads it), an [Apply_cont] to the same continuation; the simulation of
   the unboxing across calls with the shapes of the results of code
   (FlambdaReaperTypesCallsShapesProofs.v, with no return continuation
   followed by name, [RK] empty, and [NWR] the continuations that no
   handler of the first rebuild applies as its whole body) relates it to a
   state of the second run by [related_main]
   (FlambdaReaperTypesCallsShapesProofs.return_main), at an [Apply_cont]
   to the same continuation, with the environments related
   ([calls_return_states]). The rest is as in
   FlambdaReaperTypesCallsReturnsProofs.v: the value of the argument is
   rebuilt under the metadata of the node of the result
   ([FlambdaReaperTypesCallsReturnsProofs.calls_return_rebuilt]), and the
   fields of an unboxed argument pair with those of the result
   ([FlambdaReaperTypesCallsReturnsProofs.pairs_values]). The pairs are
   read off the check of the code of the fragment at its returns
   ([return_pairs], with the lemmas of
   FlambdaReaperTypesCallsCodeShapeProofs.v: the code is of the fragment,
   its returns meet the descriptions of its results, and the description
   of an unboxed result is [Unbox] of its fields, whose argument the check
   asks to be unboxed alike). *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlOption OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec
  FlambdaPrimitiveSpec FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaBindersSpec FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionSpec
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperFlowProofs
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperRebuild
  FlambdaReaperRebuildSpec FlambdaReaperCallingConventions
  FlambdaReaperCallingConventionsSpec FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesTermSpec
  FlambdaReaperTypesCallsSpec FlambdaReaperTypesUsedValuesSpec
  FlambdaReaperTypesCallsUsedSpec FlambdaReaperTypesReturnsSpec
  FlambdaReaperDeadFramesSpec FlambdaReaperTypesCallsReturnsSpec
  FlambdaReaperTypesCallsAtReturnSpec FlambdaRenameApartSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildProofs
  FlambdaReaperCallingConventionsProofs FlambdaReaperLocalFieldsProofs
  FlambdaReaperClosuresExactProofs FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesCallsSimProofs FlambdaHeapFreeSpec
  FlambdaHeapFreeProofs FlambdaNameAbstractionSpec FlambdaReaperTypesProofs
  FlambdaReaperTypesTraversalProofs FlambdaReaperTypesCallsExitProofs
  FlambdaReaperTypesCcSetsProofs FlambdaClosuresProofs
  FlambdaReaperTypesUsedValuesProofs FlambdaReaperTypesCallsProofs
  FlambdaReaperTypesReturnsProofs FlambdaReaperTypesCallsReturnsProofs
  FlambdaReaperTypesCallsShapesProofs FlambdaTermInductionProofs
  FlambdaReaperTypesCallsCodeShapeProofs.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaTypingEnv FlambdaTypingEnvSpec.
From OxCamlFlambda2Types Require FlambdaTypeMeaningProofs
  FlambdaTypeMeaningBoolProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module RP.
  Import FlambdaReaperRebuildProofs.
  Abbreviation any_kind_arguments_checked :=
    any_kind_arguments_checked (only parsing).
  Abbreviation calls_kinded := calls_kinded (only parsing).
  Abbreviation calls_kinded_of_results :=
    calls_kinded_of_results (only parsing).
  Abbreviation no_types_deps := no_types_deps (only parsing).
  Abbreviation no_types_conts := no_types_conts (only parsing).
  Abbreviation flow_fragment_free := flow_fragment_free (only parsing).
  Abbreviation in_fragment_parts := in_fragment_parts (only parsing).
End RP.
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation statics_rel_whole := statics_rel_whole (only parsing).
  Abbreviation fixes_sound := fixes_sound (only parsing).
  Abbreviation all_fixes_sound := all_fixes_sound (only parsing).
  Abbreviation landed_fixes_sound := landed_fixes_sound (only parsing).
  Abbreviation rewrite_unboxed_result_type_sound_at :=
    rewrite_unboxed_result_type_sound_at (only parsing).
End TP.
Module CP := FlambdaReaperTypesCallsProofs.
Module CX.
  Import FlambdaReaperTypesCallsExitProofs.
  Abbreviation cc_reach := cc_reach (only parsing).
  Abbreviation uc_of_calls := uc_of_calls (only parsing).
End CX.
Module RT.
  Import FlambdaReaperTypesReturnsProofs.
  Abbreviation rewrite_result_type_at_sound_in :=
    rewrite_result_type_at_sound_in (only parsing).
  Abbreviation rebuilt_value_alias := rebuilt_value_alias (only parsing).
  Abbreviation code_result_example := code_result_example (only parsing).
End RT.
Module CR.
  Import FlambdaReaperTypesCallsReturnsProofs.
  Abbreviation calls_return_alias := calls_return_alias (only parsing).
  Abbreviation calls_return_rebuilt := calls_return_rebuilt (only parsing).
  Abbreviation pairs_values := pairs_values (only parsing).
  Abbreviation calls_unboxed_code_result_gen :=
    calls_unboxed_code_result_gen (only parsing).
End CR.
Module SH.
  Import FlambdaReaperTypesCallsShapesProofs.
  Abbreviation IE := IE (only parsing).
  Abbreviation FV := FV (only parsing).
  Abbreviation uc_reach := uc_reach (only parsing).
  Abbreviation return_main := return_main (only parsing).
End SH.
Module CSP.
  Import FlambdaReaperTypesCallsCodeShapeProofs.
  Abbreviation calls_expr_codes := calls_expr_codes (only parsing).
  Abbreviation calls_expr_returns := calls_expr_returns (only parsing).
  Abbreviation args_ok2_unboxed := args_ok2_unboxed (only parsing).
  Abbreviation code_pdescs_results := code_pdescs_results (only parsing).
End CSP.
Module U.
  Import FlambdaReaperUnboxing.
  Abbreviation unit_unboxed_fields := unit_unboxed_fields (only parsing).
  Abbreviation unboxed_fields := unboxed_fields (only parsing).
  Abbreviation bound_code_my_closures := bound_code_my_closures (only parsing).
  Abbreviation unboxed_field_pairs := unboxed_field_pairs (only parsing).
  Abbreviation Unboxed := Unboxed (only parsing).
End U.
Module URP.
  Import FlambdaReaperUnboxingRefinesProofs.
  Abbreviation fields_hold := fields_hold (only parsing).
  Abbreviation plain_variable := plain_variable (only parsing).
  Abbreviation unit_unboxed_fields_fresh :=
    unit_unboxed_fields_fresh (only parsing).
End URP.
Module URS.
  Import FlambdaReaperUnboxingRefinesSpec.
  Abbreviation unboxed_arg_ok := unboxed_arg_ok (only parsing).
  Abbreviation fields_of := fields_of (only parsing).
  Abbreviation fields_alike := fields_alike (only parsing).
End URS.
Module UCS.
  Import FlambdaReaperUnboxingRefinesCallsSimProofs.
  Abbreviation ac_rel2 := ac_rel2 (only parsing).
  Abbreviation plain2 := plain2 (only parsing).
End UCS.
Module UCC.
  Import FlambdaReaperUnboxingRefinesCallsSpec.
  Abbreviation calls_unboxing_nr := calls_unboxing_nr (only parsing).
  Abbreviation calls_code := calls_code (only parsing).
  Abbreviation code_pdescs := code_pdescs (only parsing).
  Abbreviation code_exn_decision := code_exn_decision (only parsing).
  Abbreviation arg_ok := arg_ok (only parsing).
End UCC.
Module UVP.
  Import FlambdaReaperTypesUsedValuesProofs.
  Abbreviation unit_of_values_with_runs :=
    unit_of_values_with_runs (only parsing).
End UVP.

(* ======================================================================== *)
(* The first rebuild at a return                                            *)
(* ======================================================================== *)

(* The rebuild of an [Apply_cont] is an [Apply_cont] to the same
   continuation, or [Invalid]. *)
Lemma rebuild_apply_cont_cases (sol : solution) (en : rebuild_env)
    (ac : apply_cont) :
  rebuild_apply_cont sol en ac = Invalid
  ∨ ∃ ac1 : apply_cont,
      rebuild_apply_cont sol en ac = Apply_cont ac1
      ∧ ac_continuation ac1 = ac_continuation ac.
Proof.
  unfold rebuild_apply_cont, rewrite_apply_cont.
  destruct (existsb _ _); [ left; reflexivity | right ].
  eexists. split; [ reflexivity | reflexivity ].
Qed.

(* FlambdaReaperTypesCallsProofs.cc_states_used, at a return: the state of
   the second run is the rebuild of the [Apply_cont] of the first, an
   [Apply_cont] to the same continuation or [Invalid]. *)
Lemma cc_return_state (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cc ccw : node -> bool) (code_deps : finite_map code_dep) (b : bool) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  any_kind_arguments e = true ->
  results_kinded [] [] e = true ->
  well_formed_unit u e = true ->
  exits_one_value u e = true ->
  check_closed is_local (traverse_unit flag u e) T = true ->
  check_local_reads_used is_local (traverse_unit flag u e) T = true ->
  check_field_used_exact is_local (traverse_unit flag u e) T = true ->
  variables_bound_once e = true ->
  used_values T e = true ->
  cc_closed (graph_of_facts (traverse_unit flag u e)) (solution_of_tables T)
    ccw cc ->
  (∀ (id : code_id) (a a' n y : node),
     cc (Node_code_id id) = false ->
     g_accessor (graph_of_facts (traverse_unit flag u e)) a
       (Field_call_witness Known_arity_code_pointer) n ->
     g_accessor (graph_of_facts (traverse_unit flag u e)) a'
       (Field_call_witness Known_arity_code_pointer) n ->
     (s_any_source (solution_of_tables T) a' = true ->
      s_any_source (solution_of_tables T) a = true)
     ∧ (s_sources (solution_of_tables T) a' y = true ->
        s_sources (solution_of_tables T) a y = true)) ->
  (∀ (id id' : code_id) (w : node),
     cc (Node_code_id id) = false ->
     g_constructor (graph_of_facts (traverse_unit flag u e)) w
       Field_code_id_of_call_witness (Node_code_id id) ->
     g_constructor (graph_of_facts (traverse_unit flag u e)) w
       Field_code_id_of_call_witness (Node_code_id id') ->
     id' = id) ->
  (∀ id : code_id,
     cc (Node_code_id id) = false ->
     lookup id code_deps = lookup id (unit_code_deps flag u e)) ->
  ∀ (n : nat) (s : state) (ac : apply_cont),
    run n (initial_state e) = Step s -> step s <> Undefined ->
    state_expr s = Apply_cont ac ->
    ∃ (m : nat) (t : state),
      run m
        (initial_state
           (rebuild_unit_cc_with None (traverse_unit flag u e)
              (solution_of_tables T) cc code_deps b e))
      = Step t
      ∧ statics_rebuilt (graph_of_facts (traverse_unit flag u e))
          (solution_of_tables T) (state_statics s) (state_statics t)
      ∧ statics_allocated (solution_of_tables T) (state_statics s)
      ∧ (∀ (x : variable) (v : value),
           lookup x (state_vars s) = Some v ->
           s_has_usage (solution_of_tables T) (Node_variable x) = true ->
           ∃ v' : value,
             lookup x (state_vars t) = Some v'
             ∧ rebuilt_value (graph_of_facts (traverse_unit flag u e))
                 (solution_of_tables T) v (Node_variable x) v')
      ∧ (state_expr t = Invalid
         ∨ ∃ ac1 : apply_cont,
             state_expr t = Apply_cont ac1
             ∧ ac_continuation ac1 = ac_continuation ac)
      ∧ static_sets_whole (solution_of_tables T) (state_statics s)
          (state_statics t).
Proof.
  intros Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs Hcheck_exact Honce
    Hvals Hccc Hwid Hcid Hcd n s ac Hrun Hs Hac.
  pose proof (proj1 (RP.any_kind_arguments_checked (unit_codes e)) e Hdc)
    as Hcf.
  assert (Hkinded : RP.calls_kinded [] e = true).
  { apply (proj1 RP.calls_kinded_of_results e [] [] [] Hrk).
    intros k l Hl. discriminate Hl. }
  destruct (CX.cc_reach false false flag is_local u e T cc ccw code_deps b
              None Hlocal Hfrag Hcf Hkinded Hwf Hexits Hcheck Hlrs
              Hcheck_exact (fun _ _ _ _ _ _ _ _ _ _ _ _ => I)
              (RP.no_types_deps _) (RP.no_types_conts e) Hrk Hccc Hwid Hcid
              Hcd
              (FlambdaReaperClosuresExactProofs.closures_exact_of_bound_once
                 flag u e Hfrag Hwf Honce))
    as (noted & deps & cds & Hreach).
  destruct (Hreach n s Hrun Hs) as (L & m & t & Hm & Hrel & _).
  pose proof (CP.free_run_state_no_location e n s
                (proj1 (RP.flow_fragment_free _ _) e
                   (proj1 (RP.in_fragment_parts false e Hfrag)))
                Hrun)
    as Hnl.
  pose proof (UVP.unit_of_values_with_runs _ e n s Hvals Hrun) as Hov.
  destruct (CP.related_facts is_local _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
              s t (check_closed_sound is_local _ _ Hcheck)
              (check_field_used_exact_sound is_local _ _ Hcheck_exact)
              Hrel Hnl Hov)
    as (Hst & Halloc & Hvars & en & Hexpr).
  exists m, t. split; [ exact Hm | ].
  split; [ exact Hst | split; [ exact Halloc | split; [ exact Hvars | ] ] ].
  split.
  - rewrite Hexpr, Hac. cbn [rebuild_expr_cc].
    destruct (rebuild_apply_cont_cases (solution_of_tables T) en ac)
      as [-> | (ac1 & -> & Hk)];
      [ left; reflexivity | right; exists ac1; split; [ reflexivity | ] ].
    exact Hk.
  - destruct Hrel as [_ (ctx & en' & ce & rets & _ & _ & _ & _ & Hsr & _)].
    apply (TP.statics_rel_whole _ _ _ _ _ ltac:(do 10 eexists; exact Hsr)).
    + exact (FlambdaClosuresProofs.well_formed_sets_bound u e n s Hwf Hrun).
    + exact (FlambdaReaperTypesCcSetsProofs.cc_rebuilt_sets_bound _ _ _ _ _ b
               u e m t Hwf Hm).
Qed.

(* ======================================================================== *)
(* The second rebuild at a return                                           *)
(* ======================================================================== *)

(* With no return continuation followed by name, what the simulation keeps
   of the first program holds of any. *)
Lemma IE_none (p : expr) :
  SH.IE (fun _ _ => False) (fun k => k ∉ forwards p) p.
Proof.
  split; [ intros k id _ [] | split ].
  - intros id c _. split; [ intros id' [] | split ];
      [ intros id' [] | intros k id' _ [] ].
  - intros k Hk Hn. exact (Hn Hk).
Qed.

Lemma FV_none (p : expr) : SH.FV (fun _ _ => False) p [].
Proof. intros k id _ []. Qed.

(* The states of the three runs at a return. Where the run of the unit,
   which does not go wrong, is at an [Apply_cont] to a continuation that no
   handler of the first rebuild applies as its whole body, the run of the
   unit rebuilt with unboxing across calls comes to a state at an
   [Apply_cont] to the same continuation, whose static values are related
   to the unit's by [statics_rebuilt], and in which each variable of the
   unit with a use that it does not unbox has the value that the rebuild
   with changes of calling convention has for it, related by
   [rebuilt_value], and each that it unboxes has the variables of its
   fields at the paths of the fields in that value. *)
Lemma calls_return_states (local : bool) (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (b : bool) (nr : code_id -> bool)
    (sets : list set_of_closures) (n : nat) (s : state) (ac : apply_cont) :
  used_premises local flag is_local u e T sets ->
  calls_premises flag u e T cannot_change dominated to_unbox nr ->
  ~ behaves (initial_state e) Goes_wrong ->
  run n (initial_state e) = Step s ->
  state_expr s = Apply_cont ac ->
  ac_continuation ac ∉ forwards (cc_rebuilt flag u e T cannot_change b) ->
  ∃ (m : nat) (t : state) (ac' : apply_cont),
    run m
      (initial_state
         (calls_rebuilt flag u e T cannot_change dominated to_unbox b))
    = Step t
    ∧ state_expr t = Apply_cont ac'
    ∧ ac_continuation ac' = ac_continuation ac
    ∧ statics_rebuilt (graph_of_facts (traverse_unit flag u e))
        (solution_of_tables T) (state_statics s)
        (CP.values_only (state_statics t))
    ∧ statics_allocated (solution_of_tables T) (state_statics s)
    ∧ static_sets_whole (solution_of_tables T) (state_statics s)
        (CP.values_only (state_statics t))
    ∧ ∀ (x : variable) (v : value),
        lookup x (state_vars s) = Some v ->
        s_has_usage (solution_of_tables T) (Node_variable x) = true ->
        ∃ v_mid : value,
          rebuilt_value (graph_of_facts (traverse_unit flag u e))
            (solution_of_tables T) v (Node_variable x) v_mid
          ∧ (x ∈ variables_of e ->
             Keyed.lookup node_eqb (Node_variable x)
               (fst (U.unit_unboxed_fields (traverse_unit flag u e) T
                       dominated to_unbox e))
             = None ->
             lookup x (state_vars t) = Some v_mid)
          ∧ ∀ fields : U.unboxed_fields,
              Keyed.lookup node_eqb (Node_variable x)
                (fst (U.unit_unboxed_fields (traverse_unit flag u e) T
                        dominated to_unbox e))
              = Some fields ->
              URP.fields_hold (state_vars t) fields v_mid.
Proof.
  intros Hprem (Hccc & Hwid & Hcalls & Hreads) Hng Hrun Hac Hnf.
  pose proof Hprem as (Hlocal & Hleast & Hfrag & Hdc & Hrk & Hwf & Hexits
                       & Honce & Hvals & Hsets).
  destruct (CP.least_with_checks local flag is_local u e T Hlocal Hleast)
    as (Hle & Hcheck & Hlrs & Hcheck_exact).
  destruct (CP.cc_checks flag u e T cannot_change Hccc Hwid)
    as ((ccw & Hcl) & Hw & Hc).
  assert (Hs : step s <> Undefined).
  { intros Hu. apply Hng. exists (S n).
    replace (S n) with (n + 1) by lia.
    rewrite run_add, Hrun, run_succ, Hu. reflexivity. }
  destruct (cc_return_state flag is_local u e T _ ccw (unit_code_deps flag u e)
              b Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs Hcheck_exact Honce
              Hvals Hcl Hw Hc (fun _ _ => eq_refl) n s ac Hrun Hs Hac)
    as (m & t & Hm & Hst & Halloc & Hvars & Hexpr & Hwhole).
  assert (Ht : step t <> Undefined).
  { intros Hu. apply Hng.
    destruct (FlambdaReaperCallingConventionsProofs
              .rebuild_cc_refines_observably_local flag is_local u e T
                cannot_change b Hlocal Hfrag Hdc Hrk Hwf Hexits Hcheck Hlrs
                Hcheck_exact Hccc Hwid)
      as (_ & _ & Hgw).
    apply Hgw. exists (S m).
    replace (S m) with (m + 1) by lia.
    unfold rebuild_unit_cc_from_tables, rebuild_unit_cc.
    unfold initial_state, rebuild_unit_cc_with in Hm.
    rewrite run_add, Hm, run_succ, Hu. reflexivity. }
  destruct Hexpr as [Hinv | (ac1 & Ht_ac & Hk1)].
  { exfalso. apply Ht. rewrite (state_eta t), Hinv. apply step_invalid. }
  destruct (CX.uc_of_calls flag is_local u e T cannot_change dominated
              to_unbox b nr Hlocal Hfrag Hcheck Hcalls Hreads)
    as (dead & CS & NR & RCH & OV & REM & Hdead & Hdist & Huc & Hfl & Hov
        & Hrm).
  destruct (SH.uc_reach _ Hdist dead CS NR RCH OV REM (fun _ _ => False)
              (fun k => k ∉ forwards (cc_rebuilt flag u e T cannot_change b))
              _ _ Huc (IE_none _) (FV_none _) Hfl Hov Hrm m t Hm Ht)
    as (m3 & t3 & Hm3 & Hrel).
  assert (Hnf1 : ac_continuation ac1
                 ∉ forwards (cc_rebuilt flag u e T cannot_change b))
    by (rewrite Hk1; exact Hnf).
  destruct (SH.return_main _ dead CS NR RCH OV REM _ _ t t3 ac1 Hrel Ht_ac
              Hnf1)
    as (K & Huc3 & Henv & _ & Hst3 & _).
  destruct Henv as [Hplain Hunb].
  pose proof (proj1 Hst3) as Hv.
  destruct t3 as [q3 vars3 conts3 S3 hp3 rd3].
  cbn [state_expr state_vars state_statics] in Huc3, Hplain, Hunb, Hv |- *.
  rewrite Ht_ac in Huc3.
  inversion Huc3; subst.
  match goal with
  | H : UCS.ac_rel2 _ _ _ ac1 ?a |- _ =>
    destruct H as (Hk3 & _); rename a into ac3
  end.
  exists m3, (State (Apply_cont ac3) vars3 conts3 S3 hp3 rd3), ac3.
  split; [ exact Hm3 | split; [ reflexivity | ] ].
  split; [ rewrite Hk3; exact Hk1 | ].
  split; [ apply (CP.statics_rebuilt_values _ _ _ (state_statics t));
           [ exact Hv | exact Hst ] | ].
  split; [ exact Halloc | ].
  split;
    [ exact (CP.static_sets_whole_values _ _ _ (CP.values_only S3) Hv
               Hwhole) | ].
  intros x v Hx Hhux.
  destruct (Hvars x v Hx Hhux) as (v_mid & Hx_t & Hrv).
  exists v_mid. split; [ exact Hrv | split ].
  - intros Hin Hnone. cbn [state_vars]. rewrite <- Hx_t. symmetry.
    apply Hplain.
    unfold UCS.plain2, URP.plain_variable.
    unfold Keyed.is_bound. rewrite Hnone.
    destruct (URP.unit_unboxed_fields_fresh (traverse_unit flag u e) T
                dominated to_unbox e)
      as [_ Hfresh].
    rewrite (Hfresh x Hin).
    destruct (among x dead) eqn:Hd; [ | reflexivity ].
    rewrite (Hdead x Hd) in Hhux. discriminate Hhux.
  - intros fields Hfields. exact (Hunb x fields v_mid Hfields Hx_t).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* A return of code applies the return continuation. *)
Lemma applies_to_continuation (k : continuation) (e : expr) :
  ∀ ac : apply_cont, ac ∈ applies_to k e -> ac_continuation ac = k.
Proof.
  induction e as [x kind d body IH | bindings body _ IH
                 | k' ps md h body IHh IHb | handlers body Hhs IHb | ap | ac0
                 | scrutinee arms | ]
    using FlambdaTermInductionProofs.expr_deep_ind; intros ac Hin;
    cbn [applies_to handler_applies_to] in Hin.
  - exact (IH ac Hin).
  - exact (IH ac Hin).
  - apply in_app_or in Hin as [Hin | Hin]; [ exact (IHh ac Hin) | ].
    destruct (Pos.eqb k' k); [ destruct Hin | exact (IHb ac Hin) ].
  - match type of Hin with
    | context [if ?c then _ else _] => destruct c; [ destruct Hin | ]
    end.
    apply in_app_or in Hin as [Hin | Hin]; [ | exact (IHb ac Hin) ].
    apply in_flat_map in Hin as ([k' [ps md h]] & Hkh & Hin).
    rewrite Forall_forall in Hhs. exact (Hhs _ Hkh ac Hin).
  - destruct Hin.
  - destruct (Pos.eqb (ac_continuation ac0) k) eqn:E; [ | destruct Hin ].
    destruct Hin as [<- | []]. apply Pos.eqb_eq. exact E.
  - apply filter_In in Hin as [_ Hk]. apply Pos.eqb_eq. exact Hk.
  - destruct Hin.
Qed.

(* The variable of the argument of a return of code is the argument of a
   return, of the code of the unit, whose continuation is the return
   continuation of the code. *)
Lemma at_return_variable (e : expr) (s : state) (id : code_id) (i : nat)
    (code_var : variable) :
  at_return e s id i (Var code_var) ->
  returns_variable e id i code_var
  ∧ ∃ (c : code) (ac : apply_cont),
      (id, c) ∈ unit_codes e ∧ state_expr s = Apply_cont ac
      ∧ ac_continuation ac = code_return_continuation c.
Proof.
  intros (c & ac & Hin & Hs & Hac & Harg). split.
  - exists c, ac. split; [ exact Hin | split; [ exact Hac | exact Harg ] ].
  - exists c, ac. split; [ exact Hin | split; [ exact Hs | ] ].
    exact (applies_to_continuation _ _ ac Hac).
Qed.

Lemma unbox_calls_at_return_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> unbox_calls_at_return_with local fx.
Proof.
  intros Hfx flag is_local u e T cannot_change dominated to_unbox b nr sets
    tenv canon valuation valuation' n s id i code_var r type_var v Hprem
    Hcalls (Hrun & Hs & Hat & Hx & Hrn & Hhu & Henv & Hfr & Hcopies & Hfind
            & Hl)
    Hng Hnf Hin Hnone.
  pose proof Hprem as (Hlocal & Hleast & Hfrag & _ & _ & _ & _ & _ & _
                       & Hsets).
  destruct (CP.least_with_checks local flag is_local u e T Hlocal Hleast)
    as (Hle & Hcheck & _ & _).
  pose proof (check_closed_sound is_local _ _ Hcheck) as Hc.
  destruct (at_return_variable e s id i code_var Hat)
    as (Hret & c & ac & Hcin & Hse & Hk).
  assert (Hhux : s_has_usage (solution_of_tables T) (Node_variable code_var)
                 = true)
    by exact (has_usage_alias _ _ _ Hc r _ Hhu
                (CR.calls_return_alias flag is_local u e T id i code_var r
                   Hfrag Hc Hret Hrn)).
  assert (Hnf' : ac_continuation ac
                 ∉ forwards (cc_rebuilt flag u e T cannot_change b))
    by (rewrite Hk; exact (Hnf c Hcin)).
  destruct (calls_return_states local flag is_local u e T cannot_change
              dominated to_unbox b nr sets n s ac
              (CP.unit_premises_used local flag is_local u e T sets Hprem)
              Hcalls Hng Hrun Hse Hnf')
    as (m & t & ac' & Hm & Ht & Hk' & Hst & Halloc & _ & Hvars).
  destruct (Hvars code_var v Hx Hhux) as (v_mid & Hrv & Hplain & _).
  exists m, t, ac', v_mid.
  split; [ exact Hm | split; [ exact Ht | ] ].
  split; [ exists c; split; [ exact Hcin | rewrite Hk'; exact Hk ] | ].
  split; [ exact (Hplain Hin Hnone) | ].
  apply (CP.type_satisfied_values_only (state_statics t));
    [ reflexivity | ].
  apply (RT.rewrite_result_type_at_sound_in fx false Hfx is_local _ T sets
           tenv canon (state_statics s) (CP.values_only (state_statics t))
           valuation valuation' r type_var v v_mid);
    try assumption.
  - intros H. discriminate H.
  - exact (CR.calls_return_rebuilt flag is_local u e T sets id i code_var r v
             v_mid Hfrag Hc Hret Hrn Hhu Hrv).
Qed.

Theorem unbox_calls_at_return_type_end_to_end :
  unbox_calls_at_return_type_end_to_end_statement.
Proof.
  exact (unbox_calls_at_return_gen false all_fixes TP.all_fixes_sound).
Qed.

Theorem unbox_calls_at_return_type_end_to_end_landed :
  unbox_calls_at_return_type_end_to_end_landed_statement.
Proof.
  exact (unbox_calls_at_return_gen false landed_fixes TP.landed_fixes_sound).
Qed.

Theorem unbox_calls_at_return_type_end_to_end_local :
  unbox_calls_at_return_type_end_to_end_local_statement.
Proof.
  exact (unbox_calls_at_return_gen true all_fixes TP.all_fixes_sound).
Qed.

Theorem unbox_calls_at_return_end_to_end_local_landed :
  unbox_calls_at_return_end_to_end_local_landed_statement.
Proof.
  exact (unbox_calls_at_return_gen true landed_fixes TP.landed_fixes_sound).
Qed.

Lemma calls_unboxed_at_return_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> calls_unboxed_at_return_with local fx.
Proof.
  intros (Hb & Hal & Hr & Hn) flag is_local u e T cannot_change dominated
    to_unbox b nr sets tenv canon valuation valuation' n s id i code_var r
    type_var fields fields_r pairs v Hprem Hcalls
    (Hrun & Hs & Hat & Hx & Hrn & Hhu & Henv & Hfr & Hcopies & Hfind & Hl)
    Hng Hnf Hfields Hfields_r Hpairs.
  pose proof Hprem as (Hlocal & Hleast & Hfrag & _ & _ & _ & _ & _ & _
                       & Hsets).
  destruct (CP.least_with_checks local flag is_local u e T Hlocal Hleast)
    as (Hle & Hcheck & _ & _).
  pose proof (check_closed_sound is_local _ _ Hcheck) as Hc.
  pose proof Hcalls as (_ & _ & Hcalls_nr & _).
  unfold FlambdaReaperUnboxingRefinesCallsSpec.calls_unboxing_nr in Hcalls_nr.
  apply andb_true_iff in Hcalls_nr as [_ Huses].
  destruct (at_return_variable e s id i code_var Hat)
    as (Hret & c & ac & Hcin & Hse & Hk).
  assert (Hhux : s_has_usage (solution_of_tables T) (Node_variable code_var)
                 = true)
    by exact (has_usage_alias _ _ _ Hc r _ Hhu
                (CR.calls_return_alias flag is_local u e T id i code_var r
                   Hfrag Hc Hret Hrn)).
  assert (Hnf' : ac_continuation ac
                 ∉ forwards (cc_rebuilt flag u e T cannot_change b))
    by (rewrite Hk; exact (Hnf c Hcin)).
  destruct (calls_return_states local flag is_local u e T cannot_change
              dominated to_unbox b nr sets n s ac
              (CP.unit_premises_used local flag is_local u e T sets Hprem)
              Hcalls Hng Hrun Hse Hnf')
    as (m & t & ac' & Hm & Ht & Hk' & Hst & Halloc & _ & Hvars).
  destruct (Hvars code_var v Hx Hhux) as (v_mid & Hrv & _ & Hunb).
  destruct (CR.pairs_values (state_vars t) fields fields_r pairs v_mid
              (Hunb fields Hfields) Hpairs)
    as (ws & Hws & Hvals).
  pose proof (RT.rebuilt_value_alias is_local _ _ v r _ v_mid Hc
                (CR.calls_return_alias flag is_local u e T id i code_var r
                   Hfrag Hc Hret Hrn)
                Hrv)
    as Hrv_r.
  exists m, t, ac', ws.
  split; [ exact Hm | split; [ exact Ht | ] ].
  split; [ exists c; split; [ exact Hcin | rewrite Hk'; exact Hk ] | ].
  split; [ exact Hws | ].
  assert (Hsat :
    Forall2 (type_satisfied (CP.values_only (state_statics t)) valuation') ws
      (rewrite_unboxed_result_type_at fx
         (plain_context is_local (traverse_unit flag u e) T sets) tenv
         (U.bound_code_my_closures e) canon r type_var fields_r)).
  { eapply (TP.rewrite_unboxed_result_type_sound_at fx Hb Hal Hr Hn is_local
              _ T sets tenv canon (state_statics s)
              (CP.values_only (state_statics t)) valuation valuation' false);
      try eassumption.
    - exact (FlambdaReaperTypesTraversalProofs
             .block_fields_of_one_kind_traversal flag u e).
    - intros H. discriminate H. }
  clear - Hsat. induction Hsat as [ | w ty ws tys Hw _ IH]; constructor;
    [ | exact IH ].
  exact (CP.type_satisfied_values_only (state_statics t) (state_statics t) _
           _ _ eq_refl Hw).
Qed.

Theorem calls_unboxed_at_return_type_end_to_end :
  calls_unboxed_at_return_type_end_to_end_statement.
Proof.
  exact (calls_unboxed_at_return_gen false all_fixes TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_at_return_type_end_to_end_landed :
  calls_unboxed_at_return_type_end_to_end_landed_statement.
Proof.
  exact (calls_unboxed_at_return_gen false landed_fixes
           TP.landed_fixes_sound).
Qed.

Theorem calls_unboxed_at_return_type_end_to_end_local :
  calls_unboxed_at_return_type_end_to_end_local_statement.
Proof.
  exact (calls_unboxed_at_return_gen true all_fixes TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_at_return_local_landed :
  calls_unboxed_at_return_local_landed_statement.
Proof.
  exact (calls_unboxed_at_return_gen true landed_fixes
           TP.landed_fixes_sound).
Qed.

(* ======================================================================== *)
(* The pairs of an unboxed result                                           *)
(* ======================================================================== *)

(* The fragment pairs the fields of an unboxed result with those of the
   argument of a return of the code. *)
Lemma return_pairs (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox : list node)
    (nr : code_id -> bool) (id : code_id) (i : nat) (code_var : variable)
    (r : node) (fields fields_r : U.unboxed_fields) :
  UCC.calls_unboxing_nr nr (traverse_unit flag u e) T cannot_change
    (unit_code_deps flag u e) dominated to_unbox e
  = true ->
  returns_variable e id i code_var ->
  result_node flag u e id i = Some r ->
  Keyed.lookup node_eqb (Node_variable code_var)
    (fst (U.unit_unboxed_fields (traverse_unit flag u e) T dominated
            to_unbox e))
  = Some fields ->
  Keyed.lookup node_eqb r
    (fst (U.unit_unboxed_fields (traverse_unit flag u e) T dominated
            to_unbox e))
  = Some fields_r ->
  ∃ pairs : list (variable * variable * flambda_kind),
    U.unboxed_field_pairs Value (U.Unboxed fields_r) (U.Unboxed fields)
    = Some pairs.
Proof.
  intros Hnr (c & ac & Hin & Hac & Harg) Hrn Hx Hr.
  unfold UCC.calls_unboxing_nr in Hnr.
  apply andb_true_iff in Hnr as [Hce _].
  pose proof (CSP.calls_expr_codes _ _ _ _ _ _ _ _ e [] [] Hce id c Hin)
    as Hcode.
  unfold result_node in Hrn.
  destruct (lookup id (unit_code_deps flag u e)) as [cd | ] eqn:Hcd;
    [ | discriminate Hrn ].
  destruct c as [params my_closure ret exn md body].
  cbn [UCC.calls_code code_return_continuation code_body] in Hcode, Hac.
  apply andb_true_iff in Hcode as [Hcode _].
  apply andb_true_iff in Hcode as [_ Hcode].
  destruct (UCC.code_pdescs _ _ _ _ _ id md) as [[pds rds] | ] eqn:Hpd;
    [ | discriminate Hcode ].
  repeat (apply andb_true_iff in Hcode as [_ Hcode]).
  destruct (UCC.code_exn_decision _ _ _ id) as [d | ];
    [ | discriminate Hcode ].
  destruct (CSP.calls_expr_returns _ _ _ _ _ _ _ _ ret rds true body _ _
              Hcode ltac:(rewrite lookup_cons, Pos.eqb_refl; reflexivity) ac
              Hac)
    as (kinds' & Hargs).
  destruct (CSP.args_ok2_unboxed _ _ kinds' rds (ac_args ac) i code_var
              fields Hargs Harg Hx)
    as (p & Hp & Hok).
  destruct (CSP.code_pdescs_results _ _ _ _ _ id md pds rds cd Hpd Hcd i r p
              Hrn Hp)
    as [_ Hunb].
  unfold UCC.arg_ok in Hok. rewrite (Hunb fields_r Hr) in Hok.
  unfold URS.unboxed_arg_ok in Hok. unfold URS.fields_of in Hok.
  rewrite Hx in Hok. apply andb_true_iff in Hok as [Halike _].
  unfold URS.fields_alike in Halike.
  destruct (U.unboxed_field_pairs Value (U.Unboxed fields_r)
              (U.Unboxed fields))
    as [pairs | ]; [ | discriminate Halike ].
  exists pairs. reflexivity.
Qed.

Lemma calls_unboxed_pairs_at_return_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> calls_unboxed_pairs_at_return_with local fx.
Proof.
  intros Hfx flag is_local u e T cannot_change dominated to_unbox b nr sets
    tenv canon valuation valuation' n s id i code_var r type_var fields
    fields_r v Hprem Hcalls Hret Hng Hnf Hfields Hfields_r.
  pose proof Hret as (_ & _ & Hat & _ & Hrn & _).
  pose proof Hcalls as (_ & _ & Hcalls_nr & _).
  destruct (return_pairs flag u e T cannot_change dominated to_unbox nr id i
              code_var r fields fields_r Hcalls_nr
              (proj1 (at_return_variable e s id i code_var Hat)) Hrn Hfields
              Hfields_r)
    as (pairs & Hpairs).
  destruct (calls_unboxed_at_return_gen local fx Hfx flag is_local u e T
              cannot_change dominated to_unbox b nr sets tenv canon valuation
              valuation' n s id i code_var r type_var fields fields_r pairs v
              Hprem Hcalls Hret Hng Hnf Hfields Hfields_r Hpairs)
    as (m & t & ac' & ws & H).
  exists pairs, m, t, ac', ws. split; [ exact Hpairs | exact H ].
Qed.

Theorem calls_unboxed_pairs_at_return_end_to_end :
  calls_unboxed_pairs_at_return_end_to_end_statement.
Proof.
  exact (calls_unboxed_pairs_at_return_gen false all_fixes
           TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_pairs_at_return_end_to_end_landed :
  calls_unboxed_pairs_at_return_end_to_end_landed_statement.
Proof.
  exact (calls_unboxed_pairs_at_return_gen false landed_fixes
           TP.landed_fixes_sound).
Qed.

Theorem calls_unboxed_pairs_at_return_end_to_end_local :
  calls_unboxed_pairs_at_return_end_to_end_local_statement.
Proof.
  exact (calls_unboxed_pairs_at_return_gen true all_fixes
           TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_pairs_at_return_local_landed :
  calls_unboxed_pairs_at_return_local_landed_statement.
Proof.
  exact (calls_unboxed_pairs_at_return_gen true landed_fixes
           TP.landed_fixes_sound).
Qed.

Lemma calls_unboxed_code_result_pairs_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> calls_unboxed_code_result_pairs_with local fx.
Proof.
  intros Hfx flag is_local u e T cannot_change dominated to_unbox b nr sets
    tenv canon valuation valuation' n s id i code_var r type_var fields
    fields_r v Hprem Hcalls Hres Hthird Hfields Hret Hrn Hfields_r.
  pose proof Hcalls as (_ & _ & Hcalls_nr & _).
  destruct (return_pairs flag u e T cannot_change dominated to_unbox nr id i
              code_var r fields fields_r Hcalls_nr Hret Hrn Hfields Hfields_r)
    as (pairs & Hpairs).
  destruct (CR.calls_unboxed_code_result_gen local fx Hfx flag is_local u e T
              cannot_change dominated to_unbox b nr sets tenv canon valuation
              valuation' n s id i code_var r type_var fields fields_r pairs v
              Hprem Hcalls Hres Hthird Hfields Hret Hrn Hfields_r Hpairs)
    as (m & t & ws & H).
  exists pairs, m, t, ws. split; [ exact Hpairs | exact H ].
Qed.

Theorem calls_unboxed_code_result_pairs_end_to_end :
  calls_unboxed_code_result_pairs_end_to_end_statement.
Proof.
  exact (calls_unboxed_code_result_pairs_gen false all_fixes
           TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_pairs_end_to_end_landed :
  calls_unboxed_code_result_pairs_end_to_end_landed_statement.
Proof.
  exact (calls_unboxed_code_result_pairs_gen false landed_fixes
           TP.landed_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_pairs_end_to_end_local :
  calls_unboxed_code_result_pairs_end_to_end_local_statement.
Proof.
  exact (calls_unboxed_code_result_pairs_gen true all_fixes
           TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_pairs_local_landed :
  calls_unboxed_code_result_pairs_local_landed_statement.
Proof.
  exact (calls_unboxed_code_result_pairs_gen true landed_fixes
           TP.landed_fixes_sound).
Qed.

(* ======================================================================== *)
(* The example                                                              *)
(* ======================================================================== *)

Lemma calls_at_return_example_gen (fx : fixes) :
  rewrite_unboxed_result_type_at fx
    (plain_context FlambdaReaperUnboxing.Examples.no_local
       UnboxCallsExample.facts UnboxCallsExample.tables
       UnboxCallsExample.sets)
    CodeResultExample.tenv
    (FlambdaReaperUnboxing.bound_code_my_closures UnboxCallsExample.unit_expr)
    UnboxCallsExample.canon (Node_made 3) 91%positive
    AtReturnExample.fields_r
  = [this_tagged_immediate 8%Z] ->
  calls_at_return_example_with fx.
Proof.
  intros Hrw.
  destruct CP.unbox_calls_example as (Hprem & Hcalls & _ & Hrebuilt & _).
  destruct RT.code_result_example as (_ & _ & Hret & _).
  split; [ exact Hprem | split; [ exact Hcalls | split; [ exact Hret | ] ] ].
  split; [ exact CP.UnboxCallsRuns.not_wrong | ].
  split.
  { intros c Hc. vm_compute in Hc. destruct Hc as [Hc | []].
    injection Hc as <-. vm_compute. tauto. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact Hrebuilt | split; [ exact Hrw | ] ].
  exists
    (match run 7 (initial_state UnboxCallsExample.rebuilt) with
     | Step t => t
     | _ => initial_state UnboxCallsExample.rebuilt
     end),
    {| ac_continuation := 3%positive; ac_args := [Var 62%positive];
       ac_trap_action := None |}.
  split; [ vm_compute; reflexivity | split; [ vm_compute; reflexivity | ] ].
  split; [ reflexivity | split; [ vm_compute; reflexivity | ] ].
  apply FlambdaTypeMeaningBoolProofs.type_satisfied_b_iff.
  vm_compute. reflexivity.
Qed.

Theorem calls_at_return_example : calls_at_return_example_statement.
Proof. apply calls_at_return_example_gen. vm_compute. reflexivity. Qed.

Theorem calls_at_return_example_landed :
  calls_at_return_example_landed_statement.
Proof. apply calls_at_return_example_gen. vm_compute. reflexivity. Qed.
