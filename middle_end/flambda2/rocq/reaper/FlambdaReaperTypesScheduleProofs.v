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

(* The proofs of FlambdaReaperTypesScheduleSpec.v. Nothing here needs
   review.

   The proofs of FlambdaReaperTypesProofs.v read of a least solution
   ([least_either]) what [types_facts] holds: that it is closed, and the
   two facts of its derivations [usages_carry_sources] and
   [has_source_sources]. The lemmas of the rewriting are stated there of
   [types_facts] (the sections [Facts] and [Sound] of that file), those
   of a least solution being their instances ([types_facts_of_least]).
   The tables of the schedule have [types_facts]
   ([types_facts_of_schedule], from the two facts that
   FlambdaReaperScheduleProofs.v proves by an induction on the stages),
   so that the statements of types hold of them. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList OxCamlOption.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaPrimitiveSpec
  FlambdaPrimitiveProofs FlambdaSemanticsSpec FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperRebuild
  FlambdaReaperSolution
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperFlowSpec FlambdaReaperLeast FlambdaReaperLeastSpec
  FlambdaReaperLeastProofs FlambdaReaperLocalFields FlambdaReaperTypes
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs FlambdaReaperTypesTermSpec
  FlambdaReaperScheduleSpec
  FlambdaReaperScheduleExamplesSpec FlambdaReaperTypesScheduleSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxing FlambdaReaperRebuildSpec
  FlambdaReaperScheduleProofs FlambdaReaperScheduleExamplesProofs
  FlambdaReaperTypesTermProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module S.
  Import FlambdaReaperScheduleProofs.
  Abbreviation sched_usages_flow := sched_usages_flow (only parsing).
  Abbreviation sched_has_source_allocation := sched_has_source_allocation
    (only parsing).
  Abbreviation schedule_field_used_exact := schedule_field_used_exact
    (only parsing).
End S.
Module SE.
  Import FlambdaReaperScheduleExamplesProofs.
  Abbreviation example_ok_spec := example_ok_spec (only parsing).
  Abbreviation example_ok_of := example_ok_of (only parsing).
  Abbreviation schedule_examples := schedule_examples (only parsing).
  Abbreviation no_local_slots := no_local_slots (only parsing).
End SE.
Module X.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation no_local := no_local (only parsing).
  Abbreviation interface := interface (only parsing).
End X.
Module TT.
  Import FlambdaReaperTypesTermProofs.
  Abbreviation unit_of_values_exits := unit_of_values_exits (only parsing).
End TT.

(* ======================================================================== *)
(* What the proofs read of the solution                                     *)
(* ======================================================================== *)

(* The names of FlambdaReaperTypesProofs.v that this file stated in
   earlier versions, under their names here. *)
Abbreviation types_facts := FlambdaReaperTypesProofs.types_facts
  (only parsing).
Abbreviation types_facts_of_least :=
  FlambdaReaperTypesProofs.types_facts_of_least (only parsing).
Abbreviation tf_field_used_top_any_usage :=
  FlambdaReaperTypesProofs.tf_field_used_top_any_usage (only parsing).
Abbreviation tf_field_used_as_alias :=
  FlambdaReaperTypesProofs.tf_field_used_as_alias (only parsing).

Lemma types_facts_of_schedule (is_local : field -> bool) (F : facts)
    (T : tables) :
  schedule_solution is_local F T -> types_facts is_local F T.
Proof.
  intros [Hreach Hclosed].
  split; [ exact (check_closed_sound is_local F T Hclosed) | split ].
  - intros x u Hxu.
    destruct (S.sched_usages_flow is_local F T Hreach Hclosed x u Hxu)
      as [Hany Hsrc].
    split; [ | exact Hany ].
    intros s Hs. destruct (Hsrc s Hs) as [H | H]; [ right | left ]; exact H.
  - exact (S.sched_has_source_allocation is_local F T Hreach Hclosed).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

(* The rewriting is sound in the fragment of [loose]. *)
Lemma rewrite_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with loose valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' fuel m t v v' Hfacts Hlocal Hsets Henv Hfrag Halloc
    Hst Hwhole Hcopies Ht Hv Hsat.
  exact (proj1 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  fuel)
           m t v v' Ht (or_introl Hv) Hsat).
Qed.

(* The type of a symbol in the fragment of [loose]. *)
Lemma rewrite_symbol_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' s allocated Hfacts Hlocal Hsets Henv Hfrag Halloc Hst
    Hwhole Hcopies Hl.
  unfold rewrite_symbol_type, rewrite_concrete_type_of.
  set (ty := concrete_type_of tenv (Name_symbol s) Value).
  assert (Hty : type_in_fragment_with loose valuation ty
                ∧ type_satisfied statics valuation (Value_symbol s) ty).
  { unfold ty, concrete_type_of.
    destruct (Typing_env.find tenv (Name_symbol s) (Some Value))
      as [ty0 | ] eqn:Hf.
    - split; [ exact (find_fragment valuation tenv Hfrag _ _ ty0 Hf) | ].
      exact (find_satisfied_strictly statics valuation tenv (Name_symbol s)
               (Some Value) ty0 (Value_symbol s) Henv Hf eq_refl).
    - split; [ apply unknown_fragment | apply unknown_satisfied;
                                         reflexivity ]. }
  destruct Hty as [Hfr Hsat].
  pose proof (metadata_for_name_at (plain_context is_local F T sets)
                (Node_symbol s)) as [Hat Hhu].
  apply (proj2 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  (rewrite_fuel tenv ty))
           _ ty (Value_symbol s) (Value_symbol s) Hfr);
    [ | exact Hsat ].
  left. right. exists (Node_symbol s).
  split; [ | split; [ exact Hat | exact Hhu ] ].
  cbn [rebuilt_value].
  split; [ reflexivity | split; [ exact (Halloc s allocated Hl) | auto ] ].
Qed.

(* The type of a result in the fragment of [loose]. *)
Lemma rewrite_result_type_sound_in_tf (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    types_facts is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).
Proof.
  intros (Hb & Hal & Hr & Hn) is_local F T sets tenv canon statics statics'
    valuation valuation' code_var type_var v v' Hfacts Hlocal Hsets Henv Hfrag
    Halloc Hst Hwhole Hcopies Hfind Hl Hv.
  unfold rewrite_result_type, rewrite_concrete_type_of, kind_of_name.
  destruct (Typing_env.find tenv (Name_var type_var) None) as [ty0 | ] eqn:Hf;
    [ | contradiction ].
  unfold concrete_type_of. rewrite (find_with_kind tenv _ ty0 Hf).
  pose proof (find_fragment valuation tenv Hfrag _ _ ty0 Hf) as Hfr.
  pose proof (find_satisfied_strictly statics valuation tenv (Name_var type_var)
                None ty0 v Henv Hf Hl) as Hsat.
  pose proof (metadata_for_name_at (plain_context is_local F T sets)
                (Node_variable code_var)) as [Hat Hhu].
  apply (proj2 (rewrite_sound_tf fx Hb Hal Hr Hn
                  is_local F T sets tenv canon statics statics' valuation
                  valuation' loose (tf_closed is_local F T Hfacts)
                  Hfacts Hlocal Hsets Henv Hfrag Halloc Hst Hcopies Hwhole
                  (rewrite_fuel tenv ty0))
           _ ty0 v v' Hfr);
    [ | exact Hsat ].
  left. right. exists (Node_variable code_var).
  split; [ exact Hv | split; [ exact Hat | exact Hhu ] ].
Qed.

(* ======================================================================== *)
(* The metadata of a value slot                                             *)
(* ======================================================================== *)

Theorem schedule_follow_field_at : schedule_follow_field_at_statement.
Proof.
  intros is_local F T sets nodes w from m Hsched Hheld Hm.
  exact (tf_follow_field_for_set_at is_local F T
           (types_facts_of_schedule is_local F T Hsched) sets nodes w from m
           Hheld Hm).
Qed.

Theorem schedule_follow_field_some : schedule_follow_field_some_statement.
Proof.
  intros is_local F T sets nodes w from Hsched Hheld Hhs.
  exact (tf_follow_field_for_set_some is_local F T
           (types_facts_of_schedule is_local F T Hsched) sets nodes w from
           Hheld Hhs).
Qed.

(* ======================================================================== *)
(* The rewriting                                                            *)
(* ======================================================================== *)

Lemma schedule_rewrite_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    type_in_fragment_with loose valuation t ->
    rebuilt_under (graph_of_facts F) (solution_of_tables T) m v v' ->
    type_satisfied statics valuation v t ->
    type_satisfied statics' valuation' v'
      (rewrite_arbitrary fx (plain_context is_local F T sets) tenv canon fuel
         m t).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' fuel m t v v' Hsched.
  exact (rewrite_type_sound_in_tf fx loose Hfx is_local F T sets tenv canon
           statics statics' valuation valuation' fuel m t v v'
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_symbol_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    lookup s (static_values statics) = Some allocated ->
    type_satisfied statics' valuation' (Value_symbol s)
      (rewrite_symbol_type fx (plain_context is_local F T sets) tenv canon s).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' s allocated Hsched.
  exact (rewrite_symbol_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon statics statics' valuation valuation' s allocated
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_result_type_sound_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    schedule_solution is_local F T ->
    is_local_slots_only is_local ->
    sets_of_graph (graph_of_facts F) sets ->
    typing_env_satisfied_strictly statics valuation tenv ->
    env_in_fragment_with loose valuation tenv ->
    statics_allocated (solution_of_tables T) statics ->
    statics_rebuilt (graph_of_facts F) (solution_of_tables T) statics
      statics' ->
    (loose = true ->
     static_sets_whole (solution_of_tables T) statics statics') ->
    copies_valued tenv canon valuation valuation' ->
    Typing_env.find tenv (Name_var type_var) None <> None ->
    lookup type_var valuation = Some v ->
    rebuilt_value (graph_of_facts F) (solution_of_tables T) v
      (Node_variable code_var) v' ->
    type_satisfied statics' valuation' v'
      (rewrite_result_type fx (plain_context is_local F T sets) tenv canon
         code_var type_var).
Proof.
  intros Hfx is_local F T sets tenv canon statics statics' valuation
    valuation' code_var type_var v v' Hsched.
  exact (rewrite_result_type_sound_in_tf fx loose Hfx is_local F T sets tenv
           canon statics statics' valuation valuation' code_var type_var v v'
           (types_facts_of_schedule is_local F T Hsched)).
Qed.

Theorem schedule_rewrite_type_sound :
  schedule_rewrite_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_gen all_fixes false all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_type_sound_landed :
  schedule_rewrite_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_type_sound :
  schedule_rewrite_unaliased_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_gen all_fixes true all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_unaliased_type_sound_landed :
  schedule_rewrite_unaliased_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_symbol_type_sound :
  schedule_rewrite_symbol_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_gen all_fixes false
           all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_symbol_type_sound_landed :
  schedule_rewrite_symbol_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_symbol_type_sound :
  schedule_rewrite_unaliased_symbol_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_gen all_fixes true
           all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_symbol_type_sound_landed :
  schedule_unaliased_symbol_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_result_type_sound :
  schedule_rewrite_result_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_gen all_fixes false all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_result_type_sound_landed :
  schedule_rewrite_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_gen landed_fixes false
           landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_unaliased_result_type_sound :
  schedule_rewrite_unaliased_result_type_sound_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_gen all_fixes true all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_result_type_sound_landed :
  schedule_unaliased_result_type_sound_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_gen landed_fixes true
           landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

(* ======================================================================== *)
(* The two runs                                                             *)
(* ======================================================================== *)

Lemma schedule_exported_types_sound_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_gen fx false Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros H. discriminate H.
Qed.

Lemma schedule_exported_unaliased_types_sound_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_unaliased_types_sound_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst & Hwhole)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_gen fx true Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_exported_types_sound :
  schedule_exported_types_sound_statement.
Proof. exact (schedule_exported_types_sound_gen all_fixes all_fixes_sound).
Qed.

Theorem schedule_exported_types_sound_landed :
  schedule_exported_types_sound_landed_statement.
Proof.
  exact (schedule_exported_types_sound_gen landed_fixes landed_fixes_sound).
Qed.

Theorem schedule_exported_unaliased_types_sound :
  schedule_exported_unaliased_types_sound_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_exported_unaliased_types_sound_landed :
  schedule_exported_unaliased_types_sound_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_gen landed_fixes
           landed_fixes_sound).
Qed.

(* With no premise on the runs: the tables of the schedule pass the
   checks that [rebuild_exit_relation_holds] asks. *)
Lemma schedule_exported_types_sound_end_to_end_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_end_to_end_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (schedule_exported_types_sound_gen fx Hfx flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_holds flag is_local u e T b Hlocal Hslots
           Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Lemma schedule_exported_unaliased_types_sound_end_to_end_gen (fx : fixes) :
  fixes_sound fx ->
  schedule_exported_unaliased_types_sound_end_to_end_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  apply (schedule_exported_unaliased_types_sound_gen fx Hfx flag is_local u
           e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_whole_holds flag is_local u e T b Hlocal
           Hslots Hfrag Hdc Hrk Hwf Hexits (proj2 Hsched)
           (S.schedule_field_used_exact is_local _ T Hsched) Honce Hvals).
Qed.

Theorem schedule_types_end_to_end :
  schedule_types_end_to_end_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_landed :
  schedule_types_end_to_end_landed_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_gen landed_fixes
           landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end :
  schedule_unaliased_types_end_to_end_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_landed :
  schedule_unaliased_types_end_to_end_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen landed_fixes
           landed_fixes_sound).
Qed.

(* With the check of the term in place of [exits_of_values]. *)
Lemma schedule_types_end_to_end_term_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (schedule_exported_types_sound_end_to_end_gen fx Hfx flag is_local u
           e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (TT.unit_of_values_exits e Hvals)).
Qed.

Lemma schedule_unaliased_types_end_to_end_term_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_end_to_end_term_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals.
  exact (schedule_exported_unaliased_types_sound_end_to_end_gen fx Hfx flag
           is_local u e T b sets tenv canon valuation valuation' n s k vs hp
           rd sym allocated Hlocal Hslots Hfrag Hdc Hrk Hwf Hexits Hsched
           Honce (TT.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_types_end_to_end_term :
  schedule_types_end_to_end_term_statement.
Proof. exact (schedule_types_end_to_end_term_gen all_fixes all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_term_landed :
  schedule_types_end_to_end_term_landed_statement.
Proof.
  exact (schedule_types_end_to_end_term_gen landed_fixes landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term :
  schedule_unaliased_types_end_to_end_term_statement.
Proof.
  exact (schedule_unaliased_types_end_to_end_term_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_term_landed :
  schedule_unaliased_types_end_to_end_term_landed_statement.
Proof.
  exact (schedule_unaliased_types_end_to_end_term_gen landed_fixes
           landed_fixes_sound).
Qed.

(* ======================================================================== *)
(* The units with no least solution                                         *)
(* ======================================================================== *)

(* The checks of the term that the statements ask besides those of the
   rebuild, on each unit. *)
Lemma types_examples_ok :
  forallb (fun e => variables_bound_once e && unit_of_values e)
    ScheduleExamples.units
  = true.
Proof. vm_compute. reflexivity. Qed.

Theorem schedule_types_examples : schedule_types_examples_statement.
Proof.
  intros e He.
  pose proof types_examples_ok as H. rewrite forallb_forall in H.
  pose proof (H e He) as Hok.
  apply andb_true_iff in Hok as [Honce Hvals].
  split; [ exact Honce | split; [ exact Hvals | ] ].
  intros b sets tenv canon valuation valuation' n s k vs hp rd sym allocated.
  cbv zeta. intros Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SE.example_ok_spec e (SE.example_ok_of e He))
    as (Hfrag & Hargs & Hkinded & Hwf & Hexits).
  exact (schedule_types_end_to_end_term Auto X.no_local X.interface e _ b
           sets tenv canon valuation valuation' n s k vs hp rd sym allocated
           SE.no_local_slots (or_introl (fun _ => eq_refl)) Hfrag Hargs
           Hkinded Hwf Hexits (SE.schedule_examples e He) Honce Hvals Hsets
           Hrun Hstep Henv Hfr Hcopies Hl).
Qed.
