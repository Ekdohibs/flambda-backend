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

(* Proofs of FlambdaReaperTypesCallsReturnsSpec.v. This file needs no
   review.

   At a [Let] of a variable with a use that the run of the unit comes to,
   the run of the unit rebuilt with unboxing across calls comes to a state
   where each variable with a use that it does not unbox has a value that
   the rebuild relates to the value of the unit
   (FlambdaReaperTypesCallsProofs.calls_states). The node of a result of
   code is an alias of the argument of that rank at each return of the
   code (FlambdaReaperTypesReturnsProofs.return_alias), and what the
   rebuild relates at the node of the argument it relates at that of the
   result ([rebuilt_value_alias]), so the value of the argument is
   rebuilt under the metadata of the node of the result
   ([calls_return_rebuilt]), of which the type rewritten at the node holds
   (FlambdaReaperTypesReturnsProofs.rewrite_result_type_at_sound_in). *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaSemanticsProofs FlambdaWellFormedSpec FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionSpec
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperFlowProofs
  FlambdaReaperLeastSpec FlambdaReaperLocalFields FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperTypes FlambdaReaperTypesSpec
  FlambdaReaperTypesTermSpec FlambdaReaperTypesCallsSpec
  FlambdaReaperDeadFramesSpec FlambdaReaperTypesReturnsSpec
  FlambdaReaperTypesUsedValuesSpec FlambdaReaperTypesCallsUsedSpec
  FlambdaReaperTypesCallsReturnsSpec FlambdaRenameApartSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildProofs FlambdaReaperUnboxing
  FlambdaReaperUnboxingRefinesCallsSpec FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperUnboxingRefinesCallsSimProofs FlambdaReaperUnboxingFuelSpec
  FlambdaReaperTypesProofs FlambdaReaperTypesTraversalProofs
  FlambdaReaperTypesCallsProofs FlambdaReaperTypesReturnsProofs.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs FlambdaTypingEnv
  FlambdaTypingEnvSpec FlambdaTypingEnvProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module TP.
  Import FlambdaReaperTypesProofs.
  Abbreviation metadata_for_name_at := metadata_for_name_at (only parsing).
  Abbreviation fixes_sound := fixes_sound (only parsing).
  Abbreviation all_fixes_sound := all_fixes_sound (only parsing).
  Abbreviation landed_fixes_sound := landed_fixes_sound (only parsing).
  Abbreviation rewrite_unboxed_result_type_sound_at :=
    rewrite_unboxed_result_type_sound_at (only parsing).
End TP.
Module CP.
  Import FlambdaReaperTypesCallsProofs.
  Abbreviation least_with_checks := least_with_checks (only parsing).
  Abbreviation calls_states := calls_states (only parsing).
  Abbreviation unit_premises_used := unit_premises_used (only parsing).
  Abbreviation type_satisfied_values_only :=
    type_satisfied_values_only (only parsing).
  Abbreviation values_only := values_only (only parsing).
End CP.
Module RT.
  Import FlambdaReaperTypesReturnsProofs.
  Abbreviation return_alias := return_alias (only parsing).
  Abbreviation rebuilt_value_alias := rebuilt_value_alias (only parsing).
  Abbreviation rewrite_result_type_at_sound_in :=
    rewrite_result_type_at_sound_in (only parsing).
End RT.
Module U.
  Import FlambdaReaperUnboxing.
  Abbreviation unboxed_fields := unboxed_fields (only parsing).
  Abbreviation unboxed_field_pairs := unboxed_field_pairs (only parsing).
  Abbreviation Unboxed := Unboxed (only parsing).
  Abbreviation bound_code_my_closures := bound_code_my_closures (only parsing).
End U.
Module URP.
  Import FlambdaReaperUnboxingRefinesProofs.
  Abbreviation fields_hold := fields_hold (only parsing).
End URP.
Module UCS.
  Import FlambdaReaperUnboxingRefinesCallsSpec.
  Abbreviation fields_paths := fields_paths (only parsing).
  Abbreviation ufield_paths := ufield_paths (only parsing).
End UCS.
Module SIM.
  Import FlambdaReaperUnboxingRefinesCallsSimProofs.
  Abbreviation pairs_paths := pairs_paths (only parsing).
End SIM.

(* ======================================================================== *)
(* The flow at a return                                                     *)
(* ======================================================================== *)

(* The node of a result of code is an alias of the variable of the
   argument of that rank at a return of the code. *)
Lemma calls_return_alias (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (id : code_id) (i : nat) (code_var : variable) (r : node) :
  in_flow_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  returns_variable e id i code_var ->
  result_node flag u e id i = Some r ->
  s_alias (solution_of_tables T) r (Node_variable code_var) = true.
Proof.
  intros Hfrag Hc (c & ac & Hin & Hac & Harg) Hrn.
  destruct (RT.return_alias flag is_local u e T id c ac i (Var code_var) r
              Hfrag Hc Hin Hac Harg Hrn)
    as (Hal & _ & _).
  exact (alias_input _ _ _ Hc _ _ Hal).
Qed.

(* The variable of the argument of a return of code, related by the
   rebuild at its node, is rebuilt under the metadata of the node of the
   result. *)
Lemma calls_return_rebuilt (flag : reaper_preserve_direct_calls)
    (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (sets : list set_of_closures) (id : code_id) (i : nat)
    (code_var : variable) (r : node) (v v' : value) :
  in_flow_fragment e = true ->
  closed is_local (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  returns_variable e id i code_var ->
  result_node flag u e id i = Some r ->
  s_has_usage (solution_of_tables T) r = true ->
  rebuilt_value (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) v (Node_variable code_var) v' ->
  rebuilt_under (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T)
    (metadata_for_name
       (plain_context is_local (traverse_unit flag u e) T sets) r)
    v v'.
Proof.
  intros Hfrag Hc Hret Hrn Hhu Hrv.
  pose proof (calls_return_alias flag is_local u e T id i code_var r Hfrag Hc
                Hret Hrn)
    as Hsal.
  pose proof (TP.metadata_for_name_at
                (plain_context is_local (traverse_unit flag u e) T sets) r)
    as [Hat _].
  right. exists r.
  split; [ exact (RT.rebuilt_value_alias is_local _ _ v r _ v' Hc Hsal Hrv) | ].
  split; [ exact Hat | intros _; exact Hhu ].
Qed.

(* ======================================================================== *)
(* The types of an unboxed result                                           *)
(* ======================================================================== *)

Lemma rewrite_unboxed_result_type_at_variable :
  rewrite_unboxed_result_type_at_variable_statement.
Proof. intros fx ctx tenv cm canon code_var type_var fields. reflexivity. Qed.

(* The variables that a return gives an unboxed result, paired with the
   leaves of its fields, have the values at the paths of the leaves. *)
Lemma pairs_values (vars : env) (fields fields_r : U.unboxed_fields)
    (pairs : list (variable * variable * flambda_kind)) (w : value) :
  URP.fields_hold vars fields w ->
  U.unboxed_field_pairs Value (U.Unboxed fields_r) (U.Unboxed fields)
  = Some pairs ->
  ∃ ws : list value,
    Forall2
      (fun (xyk : variable * variable * flambda_kind) (w' : value) =>
         lookup (snd (fst xyk)) vars = Some w')
      pairs ws
    ∧ unboxed_values fields_r w ws.
Proof.
  intros Hhold Hpairs. unfold unboxed_values.
  change (UCS.fields_paths fields_r)
    with (UCS.ufield_paths Value (U.Unboxed fields_r)).
  pose proof (SIM.pairs_paths (U.Unboxed fields_r) Value (U.Unboxed fields)
                pairs Hpairs)
    as Hpp.
  clear Hpairs. revert Hpp.
  generalize (UCS.ufield_paths Value (U.Unboxed fields_r)) as P.
  intros P Hpp.
  induction Hpp as [ | [[x0 x'] k1] [p kp] pairs' P' Hxp _ IH].
  - exists []. split; constructor.
  - destruct IH as (ws1 & Hl1 & Hv1).
    destruct Hxp as [Hk Hp].
    destruct (Hhold p x' k1 Hp) as (w' & Hpw & Hx' & Hkw).
    exists (w' :: ws1). split; constructor; try assumption.
    split; [ exact Hpw | ]. cbn [snd] in Hk |- *. rewrite <- Hk. exact Hkw.
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Lemma unbox_calls_code_result_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> unbox_calls_code_result_with local fx.
Proof.
  intros Hfx flag is_local u e T cannot_change dominated to_unbox b nr sets
    tenv canon valuation valuation' n s id i code_var r type_var v Hprem
    Hcalls (Hrun & Hs & Hx & Hhux & Henv & Hfr & Hcopies & Hfind & Hl)
    (Hng & Hlet & Hin) Hnone Hret Hrn Hhu.
  pose proof Hprem as (Hlocal & Hleast & Hfrag & _ & _ & _ & _ & _ & _
                       & Hsets).
  destruct (CP.least_with_checks local flag is_local u e T Hlocal Hleast)
    as (Hle & Hcheck & _ & _).
  destruct (CP.calls_states local flag is_local u e T cannot_change dominated
              to_unbox b nr sets n s
              (CP.unit_premises_used local flag is_local u e T sets Hprem)
              Hcalls Hng Hrun Hlet)
    as (m & t & Hm & Hst & Halloc & _ & Hvars).
  destruct (Hvars code_var v Hx Hhux) as (v_mid & Hrv & Hplain & _).
  exists m, t, v_mid.
  split; [ exact Hm | split; [ exact (Hplain Hin Hnone) | ] ].
  apply (CP.type_satisfied_values_only (state_statics t));
    [ reflexivity | ].
  apply (RT.rewrite_result_type_at_sound_in fx false Hfx is_local _ T sets
           tenv canon (state_statics s) (CP.values_only (state_statics t))
           valuation valuation' r type_var v v_mid);
    try assumption.
  - intros H. discriminate H.
  - exact (calls_return_rebuilt flag is_local u e T sets id i code_var r v
             v_mid Hfrag (check_closed_sound is_local _ _ Hcheck) Hret Hrn
             Hhu Hrv).
Qed.

Theorem unbox_calls_code_result_type_end_to_end :
  unbox_calls_code_result_type_end_to_end_statement.
Proof.
  exact (unbox_calls_code_result_gen false all_fixes TP.all_fixes_sound).
Qed.

Theorem unbox_calls_code_result_type_end_to_end_landed :
  unbox_calls_code_result_type_end_to_end_landed_statement.
Proof.
  exact (unbox_calls_code_result_gen false landed_fixes TP.landed_fixes_sound).
Qed.

Theorem unbox_calls_code_result_type_end_to_end_local :
  unbox_calls_code_result_type_end_to_end_local_statement.
Proof.
  exact (unbox_calls_code_result_gen true all_fixes TP.all_fixes_sound).
Qed.

Theorem unbox_calls_code_result_end_to_end_local_landed :
  unbox_calls_code_result_end_to_end_local_landed_statement.
Proof.
  exact (unbox_calls_code_result_gen true landed_fixes TP.landed_fixes_sound).
Qed.

Lemma calls_unboxed_code_result_gen (local : bool) (fx : fixes) :
  TP.fixes_sound fx -> calls_unboxed_code_result_with local fx.
Proof.
  intros (Hb & Hal & Hr & Hn) flag is_local u e T cannot_change dominated
    to_unbox b nr sets tenv canon valuation valuation' n s id i code_var r
    type_var fields fields_r pairs v Hprem Hcalls
    (Hrun & Hs & Hx & Hhux & Henv & Hfr & Hcopies & Hfind & Hl)
    (Hng & Hlet & Hin) Hfields Hret Hrn Hfields_r Hpairs.
  pose proof Hprem as (Hlocal & Hleast & Hfrag & _ & _ & _ & _ & _ & _
                       & Hsets).
  destruct (CP.least_with_checks local flag is_local u e T Hlocal Hleast)
    as (Hle & Hcheck & _ & _).
  pose proof Hcalls as (_ & _ & Hcalls_nr & _).
  unfold FlambdaReaperUnboxingRefinesCallsSpec.calls_unboxing_nr in Hcalls_nr.
  apply andb_true_iff in Hcalls_nr as [_ Huses].
  destruct (CP.calls_states local flag is_local u e T cannot_change dominated
              to_unbox b nr sets n s
              (CP.unit_premises_used local flag is_local u e T sets Hprem)
              Hcalls Hng Hrun Hlet)
    as (m & t & Hm & Hst & Halloc & _ & Hvars).
  destruct (Hvars code_var v Hx Hhux) as (v_mid & Hrv & _ & Hunb).
  destruct (pairs_values (state_vars t) fields fields_r pairs v_mid
              (Hunb fields Hfields) Hpairs)
    as (ws & Hws & Hvals).
  pose proof (check_closed_sound is_local _ _ Hcheck) as Hc.
  pose proof (RT.rebuilt_value_alias is_local _ _ v r _ v_mid Hc
                (calls_return_alias flag is_local u e T id i code_var r Hfrag
                   Hc Hret Hrn)
                Hrv)
    as Hrv_r.
  exists m, t, ws. split; [ exact Hm | split; [ exact Hws | ] ].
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

Theorem calls_unboxed_code_result_end_to_end :
  calls_unboxed_code_result_end_to_end_statement.
Proof.
  exact (calls_unboxed_code_result_gen false all_fixes TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_end_to_end_landed :
  calls_unboxed_code_result_end_to_end_landed_statement.
Proof.
  exact (calls_unboxed_code_result_gen false landed_fixes
           TP.landed_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_end_to_end_local :
  calls_unboxed_code_result_end_to_end_local_statement.
Proof.
  exact (calls_unboxed_code_result_gen true all_fixes TP.all_fixes_sound).
Qed.

Theorem calls_unboxed_code_result_local_landed :
  calls_unboxed_code_result_local_landed_statement.
Proof.
  exact (calls_unboxed_code_result_gen true landed_fixes
           TP.landed_fixes_sound).
Qed.
