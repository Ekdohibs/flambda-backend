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

(* The proofs of FlambdaReaperTypesScheduleLocalSpec.v: those of
   FlambdaReaperTypesScheduleProofs.v, with the tables of the schedule
   with the fix, which have [types_facts] by the induction on the stages
   of FlambdaReaperScheduleLocalProofs.v. Nothing here needs review. *)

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
  FlambdaReaperTypesSpec FlambdaReaperTypesProofs
  FlambdaReaperScheduleLocalSpec FlambdaReaperTypesScheduleProofs
  FlambdaReaperTypesScheduleLocalSpec.
From OxCamlFlambda2Types Require Import FlambdaTypeGrammar
  FlambdaTypeGrammarProofs FlambdaTypeMeaningSpec FlambdaTypeMeaningProofs
  FlambdaBindingTime FlambdaTypingEnv FlambdaTypingEnvSpec
  FlambdaTypingEnvProofs FlambdaExpandHead FlambdaExpandHeadSpec
  FlambdaExpandHeadProofs FlambdaTypeAccessSpec FlambdaProvers
  FlambdaTypeMeaningBoolSpec FlambdaTypeMeaningBoolProofs
  FlambdaEnvAliases FlambdaEnvAliasesSpec FlambdaEnvAliasesProofs.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec
  FlambdaReaperScheduleLocalProofs FlambdaReaperTypesTermProofs.
Import ListNotations.

Module SL.
  Import FlambdaReaperScheduleLocalProofs.
  Abbreviation sched_usages_flow := sched_usages_flow (only parsing).
  Abbreviation sched_has_source_allocation := sched_has_source_allocation
    (only parsing).
  Abbreviation schedule_local_field_used_exact :=
    schedule_local_field_used_exact (only parsing).
  Abbreviation schedule_local_checks := schedule_local_checks
    (only parsing).
End SL.

(* The tables of the schedule with the fix have what the proofs of the
   rewriting read of a solution. *)
Lemma types_facts_of_schedule_local (is_local : field -> bool) (F : facts)
    (T : tables) :
  schedule_solution_local is_local F T -> types_facts is_local F T.
Proof.
  intros Hs. pose proof (proj1 Hs) as Hreach.
  pose proof (proj1 (SL.schedule_local_checks is_local F T Hs)) as Hclosed.
  split; [ exact (check_closed_sound is_local F T Hclosed) | split ].
  - intros x u Hxu.
    destruct (SL.sched_usages_flow is_local F T Hreach Hclosed x u Hxu)
      as [Hany Hsrc].
    split; [ | exact Hany ].
    intros s Hs'. destruct (Hsrc s Hs') as [H | H]; [ right | left ];
      exact H.
  - exact (SL.sched_has_source_allocation is_local F T Hreach Hclosed).
Qed.

(* ======================================================================== *)

Lemma schedule_rewrite_type_sound_local_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (fuel : nat) (m : rewrite_metadata) (t : flambda_type) (v v' : value),
    schedule_solution_local is_local F T ->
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
           (types_facts_of_schedule_local is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_symbol_type_sound_local_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (s : symbol) (allocated : statically_allocated_value),
    schedule_solution_local is_local F T ->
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
           (types_facts_of_schedule_local is_local F T Hsched)).
Qed.

Lemma schedule_rewrite_result_type_sound_local_gen (fx : fixes) (loose : bool) :
  fixes_sound fx ->
  ∀ (is_local : field -> bool) (F : facts) (T : tables)
    (sets : list set_of_closures) (tenv : Typing_env.t) (canon : canon_fn)
    (statics statics' : static_env) (valuation valuation' : env)
    (code_var type_var : variable) (v v' : value),
    schedule_solution_local is_local F T ->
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
           (types_facts_of_schedule_local is_local F T Hsched)).
Qed.

Theorem schedule_rewrite_type_sound_local :
  schedule_rewrite_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_local_gen all_fixes false all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_type_sound_local_landed :
  schedule_rewrite_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hcopies.
  apply (schedule_rewrite_type_sound_local_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_type_sound_local :
  schedule_unaliased_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_local_gen all_fixes true all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_type_sound_local_landed :
  schedule_unaliased_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    fuel m t v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_type_sound_local_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_symbol_type_sound_local :
  schedule_rewrite_symbol_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_local_gen all_fixes false
           all_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_symbol_type_sound_local_landed :
  schedule_rewrite_symbol_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_symbol_type_sound_local_gen landed_fixes false
           landed_fixes_sound);
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_symbol_type_sound_local :
  schedule_unaliased_symbol_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_local_gen all_fixes true
           all_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_symbol_type_sound_local_landed :
  schedule_unaliased_symbol_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation' s
    allocated Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_symbol_type_sound_local_gen landed_fixes true
           landed_fixes_sound);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_rewrite_result_type_sound_local :
  schedule_rewrite_result_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_local_gen all_fixes false
    all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_rewrite_result_type_sound_local_landed :
  schedule_rewrite_result_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst.
  apply (schedule_rewrite_result_type_sound_local_gen landed_fixes false
    landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros H. discriminate H.
Qed.

Theorem schedule_unaliased_result_type_sound_local :
  schedule_unaliased_result_type_sound_local_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_local_gen all_fixes true
    all_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_unaliased_result_type_sound_local_landed :
  schedule_unaliased_result_type_sound_local_landed_statement.
Proof.
  intros is_local F T sets tenv canon statics statics' valuation valuation'
    code_var type_var v v' Hsched Hlocal Hsets Henv Hfrag Halloc Hst Hwhole.
  apply (schedule_rewrite_result_type_sound_local_gen landed_fixes true
    landed_fixes_sound
           is_local F T sets tenv canon statics statics' valuation
           valuation');
    try assumption.
  intros _. exact Hwhole.
Qed.

(* ======================================================================== *)
(* The two runs                                                             *)
(* ======================================================================== *)

Lemma schedule_exported_types_sound_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_exported_types_sound_local_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_local_gen fx false Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros H. discriminate H.
Qed.

Lemma schedule_exported_unaliased_types_sound_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_unaliased_types_sound_local_with fx.
Proof.
  intros Hfx flag is_local u e T preserve_direct_calls sets tenv canon
    valuation valuation' n s k vs hp rd sym allocated Hlocal Hsched Hsets
    Hrel Hrun Hstep Henv Hfrag Hcopies Hl.
  destruct (Hrel n s k vs hp rd Hrun Hstep)
    as [Halloc (m & t & vs' & rd' & Hrun' & Hstep' & Hst & Hwhole)].
  exists m, t, vs', rd'. split; [ exact Hrun' | split; [ exact Hstep' | ] ].
  apply (schedule_rewrite_symbol_type_sound_local_gen fx true Hfx is_local
           (traverse_unit flag u e) T sets tenv canon (state_statics s)
           (state_statics t) valuation valuation' sym allocated);
    try assumption.
  intros _. exact Hwhole.
Qed.

Theorem schedule_exported_types_sound_local :
  schedule_exported_types_sound_local_statement.
Proof. exact (schedule_exported_types_sound_local_gen all_fixes
  all_fixes_sound).
Qed.

Theorem schedule_exported_types_sound_local_landed :
  schedule_exported_types_sound_local_landed_statement.
Proof.
  exact (schedule_exported_types_sound_local_gen landed_fixes
    landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_sound_local :
  schedule_unaliased_types_sound_local_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_local_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_sound_local_landed :
  schedule_unaliased_types_sound_local_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_local_gen landed_fixes
           landed_fixes_sound).
Qed.

(* With no premise on the runs: the tables of the schedule pass the
   checks that [rebuild_exit_relation_holds] asks. *)
Lemma schedule_exported_types_sound_end_to_end_local_gen (fx : fixes) :
  fixes_sound fx -> schedule_types_end_to_end_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  apply (schedule_exported_types_sound_local_gen fx Hfx flag is_local u e T b
    sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated
           Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_holds_local flag is_local u e T b Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hclosed Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched) Honce
           Hvals).
Qed.

Lemma schedule_exported_unaliased_types_sound_end_to_end_local_gen
    (fx : fixes) :
  fixes_sound fx ->
  schedule_unaliased_types_end_to_end_local_with fx.
Proof.
  intros Hfx flag is_local u e T b sets tenv canon valuation valuation' n s k
    vs hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched
    Honce Hvals Hsets Hrun Hstep Henv Hfr Hcopies Hl.
  destruct (SL.schedule_local_checks is_local _ T Hsched) as [Hclosed Hlrs].
  apply (schedule_exported_unaliased_types_sound_local_gen fx Hfx flag
    is_local u
           e T b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hsched Hsets);
    try assumption.
  exact (rebuild_exit_relation_whole_holds_local flag is_local u e T b
           Hlocal Hfrag Hdc Hrk Hwf Hexits Hclosed Hlrs
           (SL.schedule_local_field_used_exact is_local _ T Hsched) Honce
           Hvals).
Qed.

Theorem schedule_types_end_to_end_local :
  schedule_types_end_to_end_local_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_local_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_types_end_to_end_local_landed :
  schedule_types_end_to_end_local_landed_statement.
Proof.
  exact (schedule_exported_types_sound_end_to_end_local_gen landed_fixes
           landed_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_local :
  schedule_unaliased_types_end_to_end_local_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_local_gen all_fixes
           all_fixes_sound).
Qed.

Theorem schedule_unaliased_types_end_to_end_local_landed :
  schedule_unaliased_types_end_to_end_local_landed_statement.
Proof.
  exact (schedule_exported_unaliased_types_sound_end_to_end_local_gen
    landed_fixes
           landed_fixes_sound).
Qed.

(* With the check of the term in place of [exits_of_values]. *)
Theorem schedule_types_end_to_end_term_local :
  schedule_types_end_to_end_term_local_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals.
  exact (schedule_types_end_to_end_local flag is_local u e T b sets tenv
           canon valuation valuation' n s k vs hp rd sym allocated Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_types_end_to_end_term_local_landed :
  schedule_types_end_to_end_term_local_landed_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals.
  exact (schedule_types_end_to_end_local_landed flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_unaliased_types_end_to_end_term_local :
  schedule_unaliased_types_end_to_end_term_local_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals.
  exact (schedule_unaliased_types_end_to_end_local flag is_local u e T b sets
           tenv canon valuation valuation' n s k vs hp rd sym allocated Hlocal
           Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.

Theorem schedule_unaliased_end_to_end_term_local_landed :
  schedule_unaliased_end_to_end_term_local_landed_statement.
Proof.
  intros flag is_local u e T b sets tenv canon valuation valuation' n s k vs
    hp rd sym allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce Hvals.
  exact (schedule_unaliased_types_end_to_end_local_landed flag is_local u e T
           b sets tenv canon valuation valuation' n s k vs hp rd sym
           allocated Hlocal Hfrag Hdc Hrk Hwf Hexits Hsched Honce
           (FlambdaReaperTypesTermProofs.unit_of_values_exits e Hvals)).
Qed.
