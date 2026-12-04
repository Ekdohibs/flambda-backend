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

(* The traversal of every unit of the plain class of
   FlambdaReaperUnboxingRefinesWithin4Spec.v whose parameters of handlers
   are of kinds of values, in a least solution, reads the returns of its
   calls as [return_reads_ok] of FlambdaReaperUnboxingRefinesWithin11Spec.v
   asks, with a set of nodes that nothing reaches in place of [dead_read].
   Nothing here needs review.

   Two sets of made nodes grow along the traversal: [Cn x id], the
   witnesses of the calls made in the code [id] and the nodes of the
   partial applications of those of unknown arity; [Un], the fresh node of
   the exception of a call whose exception continuation has no parameter.
   [goodC]: a fact puts into a node of [Cn] only a propagate on its code id
   or a read off a node of [Cn] of the same code; it reads no node of [Un],
   aliases nothing from it and holds it in no field. [RA]: the read of a
   return of a call is into a node with a use, the toplevel return, a node
   with any usage, a node of a return of a witness, a node of [Un], the
   first parameter of an exception handler of the code of the call, which
   has the use of that code, or the node of a partial application, which
   the node with any usage of the call keeps alive. The steps but the calls
   add facts of nodes that are not made, are made by the step, or are held
   by the environment or the deps, none of them in the sets ([okn]); the
   calls add their nodes to the sets ([tstep_traverse_apply]).

   The parameters of the continuations in scope are those of handlers,
   whose masks of the rebuild the class keeps at the calls (a parameter
   that the mask keeps has a use or is the first of an exception handler:
   [mask_kept]), or nodes with any usage or of the returns of a witness
   ([EnvR]).

   In a least solution ([plain_reads]): a node of [Cn] of code with no use
   is reached by nothing; the first parameter of an exception handler of
   code with a use has any usage; a node of [Un] is [unread]. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperSolutionProofs FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin11Spec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventions
  FlambdaReaperIndirectDeadFramesTraversalProofs
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin10ShapeProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module CH.
  Import FlambdaReaperIndirectDeadFramesTraversalProofs.Chains.
  Abbreviation nodes_of := nodes_of (only parsing).
  Abbreviation code_dep_nodes := code_dep_nodes (only parsing).
  Abbreviation uinv := uinv (only parsing).
  Abbreviation ui_nodes := ui_nodes (only parsing).
  Abbreviation ui_code_deps := ui_code_deps (only parsing).
  Abbreviation ui_apply_deps := ui_apply_deps (only parsing).
  Abbreviation ui_closure_deps := ui_closure_deps (only parsing).
  Abbreviation ext_close := ext_close (only parsing).
  Abbreviation ext_add_fact := ext_add_fact (only parsing).
  Abbreviation ext_prepare_binding := ext_prepare_binding (only parsing).
  Abbreviation uinv_empty := uinv_empty (only parsing).
  Abbreviation uinv_fresh := uinv_fresh (only parsing).
  Abbreviation ok_not_made := ok_not_made (only parsing).
  Abbreviation ok_good := ok_good (only parsing).
  Abbreviation good := good (only parsing).
  Abbreviation in_cd_exn := in_cd_exn (only parsing).
  Abbreviation in_cd_return := in_cd_return (only parsing).
End CH.
Module W4S.
  Import FlambdaReaperUnboxingRefinesWithin4SimProofs.
  Abbreviation grows := grows (only parsing).
  Abbreviation grows_trans := grows_trans (only parsing).
  Abbreviation grows_refl := grows_refl (only parsing).
  Abbreviation grows_traverse := grows_traverse (only parsing).
  Abbreviation grows_traverse_named := grows_traverse_named (only parsing).
  Abbreviation grows_traverse_apply := grows_traverse_apply (only parsing).
  Abbreviation grows_apply_cont_deps := grows_apply_cont_deps (only parsing).
  Abbreviation grows_traverse_switch := grows_traverse_switch (only parsing).
  Abbreviation grows_exn_handler := grows_exn_handler (only parsing).
  Abbreviation grows_fold := grows_fold (only parsing).
  Abbreviation grows_add := grows_add (only parsing).
End W4S.
Module W11I.
  Import FlambdaReaperUnboxingRefinesWithin11IsolatedProofs.
  Abbreviation made_lt := made_lt (only parsing).
  Abbreviation not_made := not_made (only parsing).
  Abbreviation fresh_eq := fresh_eq (only parsing).
  Abbreviation static_fold_plain := static_fold_plain (only parsing).
End W11I.
Module W10S.
  Import FlambdaReaperUnboxingRefinesWithin10SimProofs.
  Abbreviation grows_traverse_code := grows_traverse_code (only parsing).
End W10S.

Abbreviation made_lt := W11I.made_lt.
Abbreviation not_made := W11I.not_made.

Definition not_ret_acc (g : fact) : Prop :=
  match g with
  | Fact_accessor _ (Field_return_of_call _) _ => False
  | _ => True
  end.

Section Reads.

Variable sol : solution.
Variable top_ret : node.

Section Sets.

Variable Cn : node -> code_id -> Prop.
Variable Un : node -> Prop.
Hypothesis HCm : ∀ x id, Cn x id -> ∃ m, x = Node_made m.
Hypothesis HUm : ∀ x, Un x -> ∃ m, x = Node_made m.

Definition cnode (x : node) : Prop := ∃ id, Cn x id.

Definition goodC (g : fact) : Prop :=
  match g with
  | Fact_alias to_ fr => ~ cnode to_ ∧ ~ Un fr
  | Fact_propagate c to_ fr =>
    (∀ id, Cn to_ id -> c = Node_code_id id) ∧ ~ Un fr
  | Fact_alias_if_any_source _ to_ fr => ~ cnode to_ ∧ ~ Un fr
  | Fact_parameter b _ t => ~ cnode b ∧ ~ cnode t
  | Fact_constructor b _ fr => ~ cnode b ∧ ~ Un fr
  | Fact_accessor to_ _ b => (∀ id, Cn to_ id -> Cn b id) ∧ ~ Un b
  | Fact_argument fr _ b => ~ Un fr ∧ ~ Un b
  | Fact_use _ _ | Fact_any_usage _ | Fact_any_source _
  | Fact_any_source_if_used _ _ => True
  end.

Definition RA (L : list fact) (g : fact) : Prop :=
  match g with
  | Fact_accessor to_ (Field_return_of_call _) w =>
    s_has_usage sol to_ = true ∨ to_ = top_ret ∨ Fact_any_usage to_ ∈ L
    ∨ (∃ b k, Fact_constructor b (Field_return_of_call k) to_ ∈ L)
    ∨ Un to_
    ∨ (∃ id, Fact_use (Node_code_id id) to_ ∈ L ∧ Cn w id)
    ∨ (∃ c nw, Fact_any_usage c ∈ L
               ∧ Fact_accessor c Field_code_id_of_call_witness nw ∈ L
               ∧ Fact_accessor nw
                   (Field_call_witness Unknown_arity_code_pointer) to_ ∈ L)
  | _ => True
  end.

Definition okn (a : acc) (x : node) : Prop :=
  ~ cnode x ∧ ~ Un x ∧ made_lt x (acc_next a).

Definition fgood (a : acc) (g : fact) : Prop :=
  goodC g ∧ RA (acc_facts a) g
  ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (acc_next a).

Definition all_good (a : acc) : Prop :=
  (∀ g, g ∈ acc_facts a -> fgood a g)
  ∧ (∀ d, d ∈ acc_apply_deps a ->
       okn a (ad_apply_closure d) ∧ okn a (ad_apply_call_witness d))
  ∧ (∀ d, d ∈ acc_closure_deps a -> okn a (cld_let_bound_name_of_the_closure d))
  ∧ (∀ id cd, (id, cd) ∈ acc_code_deps a ->
       ∀ x, x ∈ CH.code_dep_nodes cd -> okn a x)
  ∧ (∀ x id, Cn x id -> ∃ m, x = Node_made m ∧ (m < acc_next a)%positive)
  ∧ (∀ x, Un x -> ∃ m, x = Node_made m ∧ (m < acc_next a)%positive).

Lemma RA_mono (L L' : list fact) (g : fact) :
  incl L L' -> RA L g -> RA L' g.
Proof.
  intros Hi H. destruct g as [ | | t f w | | | | | | | | ]; try exact I.
  destruct f; try exact I.
  destruct H as [H | [H | [H | [(b & k & H) | [H | [(id & H1 & H2)
                 | (c & nw & H1 & H2 & H3)]]]]]].
  - left. exact H.
  - right; left. exact H.
  - right; right; left. exact (Hi _ H).
  - right; right; right; left. exists b, k. exact (Hi _ H).
  - right; right; right; right; left. exact H.
  - right; right; right; right; right; left. exists id.
    exact (conj (Hi _ H1) H2).
  - right; right; right; right; right; right. exists c, nw.
    exact (conj (Hi _ H1) (conj (Hi _ H2) (Hi _ H3))).
Qed.

Lemma made_lt_mono (x : node) (p q : positive) :
  made_lt x p -> (p <= q)%positive -> made_lt x q.
Proof. intros H Hle m Hm. specialize (H m Hm). lia. Qed.

Lemma okn_mono (a a' : acc) (x : node) :
  (acc_next a <= acc_next a')%positive -> okn a x -> okn a' x.
Proof.
  intros Hle (H1 & H2 & H3). split; [ exact H1 | split; [ exact H2 | ] ].
  exact (made_lt_mono x _ _ H3 Hle).
Qed.

Lemma okn_nm (a : acc) (x : node) : not_made x -> okn a x.
Proof.
  intros Hx. split; [ | split ].
  - intros (id & Hc). destruct (HCm x id Hc) as (m & ->).
    exact (Hx m eq_refl).
  - intros Hu. destruct (HUm x Hu) as (m & ->). exact (Hx m eq_refl).
  - intros m ->. exfalso. exact (Hx m eq_refl).
Qed.

Lemma okn_simple (a : acc) (s : simple) : okn a (node_of_simple s).
Proof. apply okn_nm. intros m. destruct s; discriminate. Qed.

Lemma free_names_nm (l : list simple) (y : node) :
  y ∈ free_names_of_simples l -> not_made y.
Proof.
  intros Hy m ->. unfold free_names_of_simples in Hy.
  apply in_flat_map in Hy as (s & _ & Hs).
  destruct s; cbn in Hs; try contradiction; destruct Hs as [E | []];
    discriminate E.
Qed.

Lemma okn_fresh (a : acc) :
  all_good a -> okn (snd (fresh a)) (fst (fresh a)).
Proof.
  intros (_ & _ & _ & _ & HC & HU). cbn [fresh fst snd acc_next].
  split; [ | split ].
  - intros (id & Hc). destruct (HC _ id Hc) as (m & E & Hm).
    injection E as <-. lia.
  - intros Hu. destruct (HU _ Hu) as (m & E & Hm). injection E as <-. lia.
  - intros m E. injection E as <-. cbn. lia.
Qed.

Lemma fgood_of_okn (a : acc) (g : fact) :
  (∀ x, x ∈ CH.nodes_of g -> okn a x) -> not_ret_acc g ->
  goodC g ∧ (∀ L, RA L g) ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (acc_next a).
Proof.
  intros H Hn. split; [ | split ].
  - destruct g as [t fr | t fr | t f b | b f fr | fr i b | b i t | c t fr
                  | c t fr | x | x | c x ]; cbn [goodC];
      cbn [CH.nodes_of] in H; try exact I.
    + split; [ exact (proj1 (H t (or_introl eq_refl)))
             | exact (proj1 (proj2 (H fr (or_intror (or_introl eq_refl))))) ].
    + split; [ intros id Hc; exfalso; apply (proj1 (H t (or_introl eq_refl)));
               exists id; exact Hc
             | exact (proj1 (proj2 (H b (or_intror (or_introl eq_refl))))) ].
    + split; [ exact (proj1 (H b (or_introl eq_refl)))
             | exact (proj1 (proj2 (H fr (or_intror (or_introl eq_refl))))) ].
    + split; [ exact (proj1 (proj2 (H fr (or_introl eq_refl))))
             | exact (proj1 (proj2 (H b (or_intror (or_introl eq_refl))))) ].
    + split; [ exact (proj1 (H b (or_introl eq_refl)))
             | exact (proj1 (H t (or_intror (or_introl eq_refl)))) ].
    + split; [ intros id Hc; exfalso;
               apply (proj1 (H t (or_intror (or_introl eq_refl))));
               exists id; exact Hc
             | exact (proj1 (proj2 (H fr (or_intror (or_intror
                                                       (or_introl eq_refl))))))
             ].
    + split; [ exact (proj1 (H t (or_intror (or_introl eq_refl))))
             | exact (proj1 (proj2 (H fr (or_intror (or_intror
                                                       (or_introl eq_refl))))))
             ].
  - intros L. destruct g as [ | | t f w | | | | | | | | ]; try exact I.
    destruct f; try exact I. destruct Hn.
  - intros x Hx. exact (proj2 (proj2 (H x Hx))).
Qed.

Lemma ag_add (L : list fact) (a : acc) :
  all_good a ->
  (∀ g, g ∈ L ->
     goodC g ∧ RA (L ++ acc_facts a) g
     ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (acc_next a)) ->
  all_good (add_facts L a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5 & H6) HL.
  split; [ | exact (conj H2 (conj H3 (conj H4 (conj H5 H6)))) ].
  intros g Hg. cbn [add_facts acc_facts acc_next] in Hg |- *.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | ].
  destruct (H1 g Hg) as (G1 & G2 & G3). split; [ exact G1 | split ].
  - apply (RA_mono (acc_facts a)); [ intros y Hy; apply in_or_app; right;
                                      exact Hy | exact G2 ].
  - exact G3.
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  acc_code_deps a' = acc_code_deps a ->
  (acc_next a <= acc_next a')%positive -> all_good a'.
Proof.
  intros (H1 & H2 & H3 & H4 & H5 & H6) E1 E2 E3 E4 Hle.
  split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - intros g Hg. rewrite E1 in Hg. destruct (H1 g Hg) as (G1 & G2 & G3).
    unfold fgood. rewrite E1.
    split; [ exact G1 | split; [ exact G2 | ] ].
    intros x Hx. exact (made_lt_mono x _ _ (G3 x Hx) Hle).
  - intros d Hd. rewrite E2 in Hd. destruct (H2 d Hd) as [K1 K2].
    exact (conj (okn_mono _ _ _ Hle K1) (okn_mono _ _ _ Hle K2)).
  - intros d Hd. rewrite E3 in Hd. exact (okn_mono _ _ _ Hle (H3 d Hd)).
  - intros id cd Hd x Hx. rewrite E4 in Hd.
    exact (okn_mono _ _ _ Hle (H4 id cd Hd x Hx)).
  - intros x id Hc. destruct (H5 x id Hc) as (m & -> & Hm). exists m.
    split; [ reflexivity | lia ].
  - intros x Hu. destruct (H6 x Hu) as (m & -> & Hm). exists m.
    split; [ reflexivity | lia ].
Qed.

Lemma ag_fresh (a : acc) :
  all_good a -> all_good (snd (fresh a)) ∧ okn (snd (fresh a)) (fst (fresh a)).
Proof.
  intros H. split; [ | exact (okn_fresh a H) ].
  apply (ag_keeps a); try reflexivity; [ exact H | cbn; lia ].
Qed.

Lemma ag_fresh_list (n : nat) :
  ∀ a, all_good a ->
  all_good (snd (fresh_list n a))
  ∧ (acc_next a <= acc_next (snd (fresh_list n a)))%positive
  ∧ ∀ x, x ∈ fst (fresh_list n a) -> okn (snd (fresh_list n a)) x.
Proof.
  induction n as [ | n IH]; intros a H;
    [ split; [ exact H | split; [ cbn; lia | intros x [] ] ] | ].
  cbn [fresh_list]. destruct (ag_fresh a H) as [G0 N0].
  destruct (fresh a) as [x0 a0] eqn:E.
  assert (Hn0 : acc_next a0 = Pos.succ (acc_next a))
    by (unfold fresh in E; injection E as _ <-; reflexivity).
  cbn [fst snd] in G0, N0.
  destruct (IH a0 G0) as (G1 & L1 & N1).
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [fst snd] in G1, L1, N1 |-
    *.
  split; [ exact G1 | split; [ lia | ] ].
  intros x [<- | Hx]; [ exact (okn_mono _ _ _ L1 N0) | exact (N1 x Hx) ].
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof. intros H. destruct s; exact H. Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> okn a (ad_apply_closure d) -> okn a (ad_apply_call_witness d) ->
  all_good (push_apply_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5 & H6) K1 K2.
  split; [ exact H1 | split; [ | exact (conj H3 (conj H4 (conj H5 H6))) ] ].
  intros d' [<- | Hd']; [ exact (conj K1 K2) | exact (H2 d' Hd') ].
Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> okn a (cld_let_bound_name_of_the_closure d) ->
  all_good (push_closure_dep d a).
Proof.
  intros (H1 & H2 & H3 & H4 & H5 & H6) Hd.
  split; [ exact H1 | split; [ exact H2 | split; [ | exact (conj H4 (conj H5
    H6)) ] ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H3 d' Hd') ].
Qed.

Lemma note_simples_next (l : list simple) :
  ∀ a, acc_next (note_simples l a) = acc_next a.
Proof.
  unfold note_simples. induction l as [ | s l IH]; intros a; [ reflexivity | ].
  cbn [List.fold_left]. rewrite IH. destruct s; reflexivity.
Qed.

(* Closes the conditions of a fact all of whose nodes are [okn]. *)
Ltac okn_close H :=
  first [ apply okn_simple
        | assumption
        | apply okn_nm; let m := fresh in intros m; discriminate
        | apply okn_nm; eapply free_names_nm; eassumption
        | solve [ eapply okn_mono; [ | eassumption ];
                  rewrite ?note_simples_next;
                  cbn [acc_next note_simple add_facts add_fact fresh snd];
                  rewrite ?note_simples_next; lia ]
        | solve [ eauto ] ].

Ltac fact_ok H :=
  let F := fresh "F" in
  match goal with
  | |- goodC ?g ∧ RA _ ?g ∧ (∀ _, _ -> made_lt _ (acc_next ?a)) =>
    assert (F : (∀ x, x ∈ CH.nodes_of g -> okn a x) ∧ not_ret_acc g);
    [ split; [ let y := fresh "y" in let Hy := fresh "Hy" in
               intros y Hy; cbn [CH.nodes_of] in Hy;
               repeat match type of Hy with
                      | _ ∈ (_ :: _) => destruct Hy as [<- | Hy];
                                        [ okn_close H | ]
                      | _ ∈ [] => destruct Hy
                      end
             | exact I ]
    | let G := fresh "G" in
      pose proof (fgood_of_okn _ _ (proj1 F) (proj2 F)) as G;
      exact (conj (proj1 G) (conj (proj1 (proj2 G) _) (proj2 (proj2 G)))) ]
  end.

Ltac facts_tac H :=
  let g := fresh "g" in let Hg := fresh "Hg" in
  intros g Hg;
  repeat match type of Hg with
  | In _ (_ ++ _) => apply in_app_or in Hg; destruct Hg as [Hg | Hg]
  | In _ (map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_map_iff in Hg; destruct Hg as [y [Hg Hy]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in let Hy := fresh "Hy" in
    apply in_flat_map in Hg; destruct Hg as [y [Hy Hg]]
  | In _ (_ :: _) => destruct Hg as [Hg | Hg]
  | In _ [] => destruct Hg
  | In _ (match ?t with _ => _ end) => destruct t
  end;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; fact_ok H.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage. pose proof (ag_note s a H) as H'.
  destruct (env_current_code_id env); apply ag_add; try exact H';
    facts_tac H'.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  okn a x -> okn a y -> all_good a -> all_good (cond_alias env x y a).
Proof.
  intros Hx Hy H. unfold cond_alias.
  destruct (env_current_code_id env); apply ag_add; try exact H; facts_tac H.
Qed.

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  okn a base -> all_good a -> all_good (block_deps base fields a).
Proof.
  intros Hb H. unfold block_deps.
  pose proof (ag_notes fields a H) as H'.
  apply ag_add; [ exact H' | ]. facts_tac H'.
Qed.

Lemma ag_fresh' (a : acc) :
  all_good a ->
  all_good (snd (fresh a)) ∧ okn (snd (fresh a)) (fst (fresh a))
  ∧ acc_next (snd (fresh a)) = Pos.succ (acc_next a).
Proof.
  intros H. destruct (ag_fresh a H) as [G N]. exact (conj G (conj N eq_refl)).
Qed.

Ltac ag_auto H :=
  repeat first
    [ exact H
    | apply ag_add; [ | facts_tac H ]
    | apply ag_note
    | apply ag_notes
    | apply ag_cond_any_usage
    | apply ag_block_deps; [ apply okn_nm; intros ? ?; discriminate | ]
    | destruct (prim_has_arbitrary_effects _) ].

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros H. unfold traverse_prim.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    destruct args as [ | s0 [ | s1 rest ] ]; cbn beta iota;
    try (pose proof (ag_note s0 a H) as H0);
    try (pose proof (ag_cond_any_usage env (Var x) a H) as H1);
    ag_auto H; try (ag_auto H0); try (ag_auto H1).
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  ∀ a, all_good a ->
  (∀ base c, (base, c) ∈ closures -> okn a base) ->
  (∀ f n, (f, n) ∈ function_slots -> okn a n) ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  unfold record_set_of_closures_deps. cbv zeta.
  match goal with
  | |- context [filter ?f (compact value_slots)] =>
    generalize (filter f (compact value_slots)) as vs
  end.
  intros vs.
  induction closures as [ | [base code] closures IH]; intros a H Hc Hf;
    [ exact H | ].
  cbn [List.fold_left].
  assert (Hb : okn a base) by exact (Hc _ _ (or_introl eq_refl)).
  set (a1 := match code with
             | Some id => push_closure_dep
                            {| cld_let_bound_name_of_the_closure := base;
                               cld_closure_code_id := id |} a
             | None => a
             end).
  assert (H1 : all_good a1 ∧ acc_next a1 = acc_next a).
  { unfold a1. destruct code; [ | exact (conj H eq_refl) ].
    split; [ apply ag_push_closure; [ exact H | exact Hb ] | reflexivity ]. }
  destruct H1 as [H1 E1].
  pose proof (ag_notes (map snd vs) a1 H1) as H2.
  assert (E2 : acc_next (note_simples (map snd vs) a1) = acc_next a)
    by (rewrite note_simples_next; exact E1).
  assert (Hg : all_good (add_facts
             (map (fun '(w, s) =>
                     Fact_constructor base (Field_value_slot w)
                       (node_of_simple s)) vs
              ++ map (fun '(f, closure) =>
                        Fact_constructor base (Field_function_slot f) closure)
                   function_slots)
             (note_simples (map snd vs) a1))).
  { apply ag_add; [ exact H2 | ].
    assert (Hb' : okn (note_simples (map snd vs) a1) base)
      by (apply (okn_mono a); [ lia | exact Hb ]).
    assert (Hf' : ∀ f n, (f, n) ∈ function_slots ->
              okn (note_simples (map snd vs) a1) n)
      by (intros f n Hin; apply (okn_mono a); [ lia | exact (Hf f n Hin) ]).
    facts_tac H2. }
  apply IH; [ exact Hg | | ].
  - intros b c Hin. apply (okn_mono a); [ cbn; lia | ].
    exact (Hc b c (or_intror Hin)).
  - intros f n Hin. apply (okn_mono a); [ cbn; lia | exact (Hf f n Hin) ].
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a ->
    all_good (snd (closures_of_set x slot others decls a))
    ∧ (acc_next a <= acc_next (snd (closures_of_set x slot others decls
      a)))%positive
    ∧ ∀ f n id, (f, n, id) ∈ fst (closures_of_set x slot others decls a) ->
        okn (snd (closures_of_set x slot others decls a)) n.
Proof.
  induction decls as [ | [f id] decls IH]; intros a H;
    [ split; [ exact H | split; [ cbn; lia | intros ? ? ? [] ] ] | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b ∧ okn b name ∧ (acc_next a <= acc_next b)%positive).
  { destruct (Pos.eqb f slot).
    - injection E as <- <-. split; [ exact H | split; [ | lia ] ].
      apply okn_nm. intros m; discriminate.
    - destruct (lookup f others).
      + injection E as <- <-. split; [ exact H | split; [ | lia ] ].
        apply okn_nm. intros m; discriminate.
      + destruct (ag_fresh' a H) as (G0 & N0 & E0). rewrite E in G0, N0, E0.
        cbn [fst snd] in *. split; [ exact G0 | split; [ exact N0 | lia ] ]. }
  destruct Hb as (Hb & Hn & Hle).
  destruct (IH b Hb) as (G1 & L1 & N1).
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  cbn [fst snd] in G1, L1, N1 |- *. split; [ exact G1 | split; [ lia | ] ].
  intros f' n' id' [Ee | Hin];
    [ injection Ee as <- <- <-; exact (okn_mono _ _ _ L1 Hn) | ].
  exact (N1 f' n' id' Hin).
Qed.

Lemma ag_traverse_named (env : traverse_env) (x : variable) (d : named)
    (a : acc) :
  all_good a -> all_good (traverse_named env x d a).
Proof.
  intros H.
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named].
  - pose proof (ag_note s a H) as H'. apply ag_add; [ exact H' | ].
    facts_tac H'.
  - apply ag_traverse_prim. exact H.
  - apply ag_record_set; [ exact H | | ].
    + intros b c [E | []]. injection E as <- _.
      apply okn_nm. intros m; discriminate.
    + intros f n [].
  - unfold traverse_closure_of_set.
    destruct (among slot (map fst (compact decls))); [ | exact H ].
    destruct (ag_closures_of_set x slot (set_closures_of env x)
                (compact decls) a H) as (G0 & L0 & N0).
    destruct (closures_of_set x slot (set_closures_of env x) (compact decls)
                a) as [closures b] eqn:E.
    cbn [fst snd] in G0, L0, N0.
    apply ag_record_set; [ exact G0 | | ].
    + intros base c Hin. apply in_map_iff in Hin
        as ([[f n] id] & E1 & Hin). injection E1 as <- _.
      exact (N0 f n id Hin).
    + intros f n Hin. apply in_map_iff in Hin
        as ([[f' n'] id] & E1 & Hin). injection E1 as <- <-.
      exact (N0 f' n' id Hin).
  - pose proof (ag_note c a H) as H'. apply ag_add; [ exact H' | ].
    facts_tac H'.
  - pose proof (ag_note c a H) as H'. apply ag_add; [ exact H' | ].
    facts_tac H'.
  - pose proof (ag_note c a H) as H'. apply ag_add; [ exact H' | ].
    facts_tac H'.
Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a ->
  all_good (snd (find_cont env c n a))
  ∧ (acc_next a <= acc_next (snd (find_cont env c n a)))%positive
  ∧ incl (acc_facts a) (acc_facts (snd (find_cont env c n a)))
  ∧ (lookup c (FlambdaReaperTraversal.env_conts env) = None ->
     ∀ p, p ∈ fst (find_cont env c n a) ->
       okn (snd (find_cont env c n a)) p
       ∧ Fact_any_usage p ∈ acc_facts (snd (find_cont env c n a))).
Proof.
  intros H. unfold find_cont.
  destruct (lookup c _) as [ps | ] eqn:L.
  { split; [ exact H | split; [ cbn; lia | split; [ intros y Hy; exact Hy
                                                   | intros E; discriminate E ]
             ] ]. }
  destruct (ag_fresh_list n a H) as (G0 & L0 & N0).
  pose proof (FlambdaReaperLeastProofs.AutoWidgets.fresh_list_spec n a)
    as (F0 & _).
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd fst] in G0, L0, N0, F0 |-
    *.
  split; [ | split; [ cbn; lia | split ] ].
  - apply ag_add; [ exact G0 | ]. facts_tac G0.
  - intros y Hy. cbn [add_facts acc_facts]. apply in_or_app. right.
    rewrite F0. exact Hy.
  - intros _ p Hp. split; [ exact (N0 p Hp) | ].
    cbn [add_facts acc_facts]. apply in_or_app. left. apply in_map. exact Hp.
Qed.

Lemma ag_add_apply (env : traverse_env) (id : code_id) (cl cw : node)
    (b : bool) (a : acc) :
  okn a cl -> okn a cw -> all_good a ->
  all_good (add_apply env id cl cw b a)
  ∧ (acc_next a <= acc_next (add_apply env id cl cw b a))%positive.
Proof.
  intros Hc Hw H. unfold add_apply. destruct b.
  - destruct (ag_fresh' a H) as (G1 & N1 & E1).
    destruct (fresh a) as [n1 a1] eqn:F1. cbn [snd fst] in G1, N1, E1.
    destruct (ag_fresh' a1 G1) as (G2 & N2 & E2).
    destruct (fresh a1) as [n2 a2] eqn:F2. cbn [snd fst] in G2, N2, E2.
    assert (Hc2 : okn a2 cl) by (apply (okn_mono a); [ lia | exact Hc ]).
    assert (Hw2 : okn a2 cw) by (apply (okn_mono a); [ lia | exact Hw ]).
    assert (N1' : okn a2 n1) by (apply (okn_mono a1); [ lia | exact N1 ]).
    split; [ | cbn; lia ].
    apply ag_push_apply.
    + apply ag_add; [ exact G2 | facts_tac G2 ].
    + exact N1'.
    + exact N2.
  - split; [ | cbn; lia ]. apply ag_push_apply; assumption.
Qed.

Lemma ag_apply_cont_deps (env : traverse_env) (ac : apply_cont) (a : acc) :
  (∀ k ps p, (k, ps) ∈ FlambdaReaperTraversal.env_conts env -> p ∈ ps ->
     okn a p) ->
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros Henv H. unfold apply_cont_deps.
  destruct (ag_find_cont env (ac_continuation ac) (length (ac_args ac)) a H)
    as (Hb & Lb & _ & Hnew).
  unfold find_cont in *.
  destruct (lookup (ac_continuation ac) _) as [ps | ] eqn:L.
  - cbn [fst snd] in *. pose proof (ag_notes (ac_args ac) a H) as H'.
    apply ag_add; [ exact H' | ].
    assert (Hp : ∀ p, p ∈ ps -> okn (note_simples (ac_args ac) a) p).
    { intros p Hp. apply (okn_mono a); [ rewrite note_simples_next; lia | ].
      exact (Henv _ ps p (lookup_in _ _ _ L) Hp). }
    intros g Hg. apply in_map_iff in Hg as ([p s] & <- & Hin).
    pose proof (Hp p (in_combine_l _ _ _ _ Hin)) as Np. fact_ok H'.
  - destruct (fresh_list (length (ac_args ac)) a) as [ps b] eqn:E.
    cbn [fst snd] in *. specialize (Hnew eq_refl).
    pose proof (ag_notes (ac_args ac) _ Hb) as H'.
    apply ag_add; [ exact H' | ].
    intros g Hg. apply in_map_iff in Hg as ([p s] & <- & Hin).
    destruct (Hnew p (in_combine_l _ _ _ _ Hin)) as [Np _].
    assert (Np' : okn (note_simples (ac_args ac)
                         (add_facts (map Fact_any_usage ps) b)) p)
      by (eapply okn_mono; [ | exact Np ]; rewrite note_simples_next; lia).
    fact_ok H'.
Qed.

Lemma ag_traverse_switch (env : traverse_env) (s : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  (∀ k ps p, (k, ps) ∈ FlambdaReaperTraversal.env_conts env -> p ∈ ps ->
     okn a p) ->
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros Henv H. unfold traverse_switch.
  assert (Hle : ∀ b, (acc_next a <= acc_next b)%positive ->
            (∀ k ps p, (k, ps) ∈ FlambdaReaperTraversal.env_conts env ->
               p ∈ ps -> okn b p))
    by (intros b Hb k ps p Hk Hp; exact (okn_mono _ _ _ Hb (Henv k ps p Hk
      Hp))).
  assert (Hc : all_good (cond_any_usage env s a)
               ∧ (acc_next a <= acc_next (cond_any_usage env s a))%positive).
  { split; [ apply ag_cond_any_usage; exact H | ].
    unfold cond_any_usage. destruct (env_current_code_id env); cbn;
      destruct s; cbn; lia. }
  destruct Hc as [Hc Lc]. revert Hc Lc.
  generalize (cond_any_usage env s a).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb Lb;
    [ exact Hb | ].
  cbn [List.fold_left]. apply IH.
  - apply ag_apply_cont_deps; [ exact (Hle b Lb) | exact Hb ].
  - pose proof (W4S.grows_apply_cont_deps env ac b) as G.
    destruct G as (_ & _ & _ & _ & _ & G). lia.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | facts_tac H ].
Qed.

Lemma in_cdn_my (cd : code_dep) : cd_my_closure cd ∈ CH.code_dep_nodes cd.
Proof. left. reflexivity. Qed.

Lemma in_cdn_known (cd : code_dep) :
  cd_known_arity_call_witness cd ∈ CH.code_dep_nodes cd.
Proof. right; right; left. reflexivity. Qed.

Lemma in_cdn_params (cd : code_dep) (x : node) :
  x ∈ cd_params cd -> x ∈ CH.code_dep_nodes cd.
Proof. intros H. right; right; right. apply in_or_app. left. exact H. Qed.

Lemma in_cdn_unknown (cd : code_dep) (x : node) :
  x ∈ cd_unknown_arity_call_witnesses cd -> x ∈ CH.code_dep_nodes cd.
Proof.
  intros H. right; right; right. apply in_or_app. right. apply in_or_app.
  right. exact H.
Qed.

Lemma ag_code_aliases (id : code_id) (cd : code_dep)
    (params : list variable) (mc : variable) (a : acc) :
  all_good a -> (id, cd) ∈ acc_code_deps a ->
  all_good
    (add_facts
       (Fact_alias (Node_variable mc) (cd_my_closure cd)
        :: map (fun '(p, arg) => Fact_alias (Node_variable p) arg)
             (combine params (cd_params cd))) a).
Proof.
  intros H Hin. pose proof (proj1 (proj2 (proj2 (proj2 H))) id cd Hin) as Hcd.
  assert (N1 : okn a (cd_my_closure cd)) by exact (Hcd _ (in_cdn_my cd)).
  apply ag_add; [ exact H | ].
  intros g [<- | Hg]; [ fact_ok H | ].
  apply in_map_iff in Hg as ([q arg] & <- & Hc).
  assert (N2 : okn a arg)
    by exact (Hcd _ (in_cdn_params cd arg (in_combine_r _ _ _ _ Hc))).
  fact_ok H.
Qed.

Lemma ag_apply_dep_facts (cds : finite_map code_dep) (d : apply_dep)
    (a : acc) :
  (∀ id cd, (id, cd) ∈ cds -> ∀ x, x ∈ CH.code_dep_nodes cd -> okn a x) ->
  okn a (ad_apply_closure d) -> okn a (ad_apply_call_witness d) ->
  ∀ g, g ∈ apply_dep_facts cds d ->
    goodC g ∧ (∀ L, RA L g) ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (acc_next a).
Proof.
  intros Hcds Hcl Hcw g Hg. unfold apply_dep_facts in Hg.
  destruct (lookup (ad_apply_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ _ (lookup_in _ _ _ L)) as Hcd.
    assert (N1 : okn a (cd_known_arity_call_witness cd))
      by exact (Hcd _ (in_cdn_known cd)).
    assert (N2 : okn a (cd_my_closure cd)) by exact (Hcd _ (in_cdn_my cd)).
    unfold alias_for_caller in Hg.
    destruct (ad_function_containing_apply_expr d) as [c | ];
      destruct Hg as [<- | [<- | []]];
      (apply fgood_of_okn; [ | exact I ]);
      intros y Hy; cbn [CH.nodes_of] in Hy;
      repeat (destruct Hy as [<- | Hy]; [ okn_close H | ]); destruct Hy.
  - destruct (ad_function_containing_apply_expr d) as [c | ];
      destruct Hg as [<- | [<- | []]];
      (apply fgood_of_okn; [ | exact I ]);
      intros y Hy; cbn [CH.nodes_of] in Hy;
      repeat (destruct Hy as [<- | Hy]; [ okn_close H | ]); destruct Hy.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  (∀ id cd, (id, cd) ∈ cds -> ∀ x, x ∈ CH.code_dep_nodes cd -> okn a x) ->
  okn a (cld_let_bound_name_of_the_closure d) ->
  all_good a ->
  all_good (add_closure_dep cds d a)
  ∧ (acc_next a <= acc_next (add_closure_dep cds d a))%positive.
Proof.
  intros Hcds Hn H. unfold add_closure_dep.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ] eqn:L.
  - pose proof (Hcds _ _ (lookup_in _ _ _ L)) as Hcd.
    assert (N1 : okn a (cd_known_arity_call_witness cd))
      by exact (Hcd _ (in_cdn_known cd)).
    assert (N2 : okn a (cd_my_closure cd)) by exact (Hcd _ (in_cdn_my cd)).
    split; [ | cbn; lia ].
    apply ag_add; [ exact H | ].
    intros g Hg. destruct Hg as [<- | [<- | Hg]]; [ fact_ok H | fact_ok H | ].
    destruct (cd_unknown_arity_call_witnesses cd) as [ | w ws] eqn:Ew;
      [ destruct Hg | ].
    destruct Hg as [<- | []].
    assert (Nw : okn a w).
    { apply Hcd. apply in_cdn_unknown. rewrite Ew. left. reflexivity. }
    fact_ok H.
  - destruct (ag_fresh' a H) as (G0 & N0 & E0).
    destruct (fresh a) as [w b] eqn:E. cbn [fst snd] in G0, N0, E0.
    assert (Hn' : okn b (cld_let_bound_name_of_the_closure d))
      by (apply (okn_mono a); [ lia | exact Hn ]).
    split; [ | cbn; lia ].
    apply ag_add; [ exact G0 | facts_tac G0 ].
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  all_good a -> all_good (resolve_delayed_deps syms a).
Proof.
  intros H. pose proof H as (H1 & H2 & H3 & H4 & H5 & H6).
  unfold resolve_delayed_deps. cbv zeta.
  set (cds := acc_code_deps a) in *.
  set (b := add_facts _ a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ].
    intros g Hg. apply in_flat_map in Hg as (d & Hd & Hg).
    destruct (H2 d Hd) as [K1 K2].
    destruct (ag_apply_dep_facts cds d a H4 K1 K2 g Hg) as (G1 & G2 & G3).
    exact (conj G1 (conj (G2 _) G3)). }
  assert (Hc : ∀ l c,
            (∀ d, d ∈ l -> okn c (cld_let_bound_name_of_the_closure d)) ->
            (∀ id cd, (id, cd) ∈ cds -> ∀ x, x ∈ CH.code_dep_nodes cd ->
               okn c x) ->
            all_good c ->
            all_good (List.fold_left (fun a d => add_closure_dep cds d a)
                        l c)).
  { induction l as [ | d l IH]; intros c Hl Hcd Hc; [ exact Hc | ].
    cbn [List.fold_left].
    destruct (ag_add_closure_dep cds d c Hcd (Hl d (or_introl eq_refl)) Hc)
      as [G1 L1].
    apply IH; [ | | exact G1 ].
    - intros d' Hd'. apply (okn_mono c); [ exact L1 | ].
      apply Hl. right. exact Hd'.
    - intros id cd Hin x Hx. apply (okn_mono c); [ exact L1 | ].
      exact (Hcd id cd Hin x Hx). }
  pose proof (Hc (acc_closure_deps a) b H3 H4 Hb) as Hfold.
  apply ag_add; [ exact Hfold | facts_tac Hfold ].
Qed.

End Sets.

(* ======================================================================== *)
(* The sets grow at the calls                                               *)
(* ======================================================================== *)

Definition sub_sets (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (p : positive) : Prop :=
  (∀ x id, Cn x id -> Cn' x id) ∧ (∀ x, Un x -> Un' x)
  ∧ (∀ x id, Cn' x id -> Cn x id ∨ ∃ m, x = Node_made m ∧ (p <= m)%positive)
  ∧ (∀ x, Un' x -> Un x ∨ ∃ m, x = Node_made m ∧ (p <= m)%positive).

Lemma same_below (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (p : positive) (x : node) :
  sub_sets Cn Cn' Un Un' p -> made_lt x p ->
  (∀ id, Cn' x id -> Cn x id) ∧ (Un' x -> Un x).
Proof.
  intros (S1 & S2 & S3 & S4) Hx. split.
  - intros id H. destruct (S3 x id H) as [H' | (m & -> & Hm)]; [ exact H' | ].
    specialize (Hx m eq_refl). lia.
  - intros H. destruct (S4 x H) as [H' | (m & -> & Hm)]; [ exact H' | ].
    specialize (Hx m eq_refl). lia.
Qed.

Lemma goodC_grow (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (p : positive) (g : fact) :
  sub_sets Cn Cn' Un Un' p ->
  (∀ x, x ∈ CH.nodes_of g -> made_lt x p) ->
  goodC Cn Un g -> goodC Cn' Un' g.
Proof.
  intros HS Hn Hg.
  assert (Q : ∀ x, x ∈ CH.nodes_of g ->
            (∀ id, Cn' x id -> Cn x id) ∧ (Un' x -> Un x))
    by (intros x Hx; exact (same_below _ _ _ _ _ x HS (Hn x Hx))).
  destruct g as [t fr | t fr | t f b | b f fr | fr i b | b i t | c t fr
                | c t fr | x | x | c x ]; cbn [goodC] in *;
    cbn [CH.nodes_of] in Q; try exact I.
  - destruct Hg as [G1 G2]. split.
    + intros (id & Hc). apply G1. exists id.
      exact (proj1 (Q t (or_introl eq_refl)) id Hc).
    + intros Hu. apply G2. exact (proj2 (Q fr (or_intror (or_introl eq_refl)))
                                    Hu).
  - destruct Hg as [G1 G2]. split.
    + intros id Hc. apply (proj1 HS). apply G1.
      exact (proj1 (Q t (or_introl eq_refl)) id Hc).
    + intros Hu. apply G2. exact (proj2 (Q b (or_intror (or_introl eq_refl)))
                                    Hu).
  - destruct Hg as [G1 G2]. split.
    + intros (id & Hc). apply G1. exists id.
      exact (proj1 (Q b (or_introl eq_refl)) id Hc).
    + intros Hu. apply G2. exact (proj2 (Q fr (or_intror (or_introl eq_refl)))
                                    Hu).
  - destruct Hg as [G1 G2]. split.
    + intros Hu. apply G1. exact (proj2 (Q fr (or_introl eq_refl)) Hu).
    + intros Hu. apply G2. exact (proj2 (Q b (or_intror (or_introl eq_refl)))
                                    Hu).
  - destruct Hg as [G1 G2]. split.
    + intros (id & Hc). apply G1. exists id.
      exact (proj1 (Q b (or_introl eq_refl)) id Hc).
    + intros (id & Hc). apply G2. exists id.
      exact (proj1 (Q t (or_intror (or_introl eq_refl))) id Hc).
  - destruct Hg as [G1 G2]. split.
    + intros id Hc. apply G1.
      exact (proj1 (Q t (or_intror (or_introl eq_refl))) id Hc).
    + intros Hu. apply G2.
      exact (proj2 (Q fr (or_intror (or_intror (or_introl eq_refl)))) Hu).
  - destruct Hg as [G1 G2]. split.
    + intros (id & Hc). apply G1. exists id.
      exact (proj1 (Q t (or_intror (or_introl eq_refl))) id Hc).
    + intros Hu. apply G2.
      exact (proj2 (Q fr (or_intror (or_intror (or_introl eq_refl)))) Hu).
Qed.

Lemma RA_sets_mono (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (L : list fact) (g : fact) :
  (∀ x id, Cn x id -> Cn' x id) -> (∀ x, Un x -> Un' x) ->
  RA Cn Un L g -> RA Cn' Un' L g.
Proof.
  intros S1 S2 H. destruct g as [ | | t f w | | | | | | | | ]; try exact I.
  destruct f; try exact I.
  destruct H as [H | [H | [H | [H | [H | [(id & H1 & H2) | H]]]]]];
    [ left | right; left | right; right; left | right; right; right; left
    | right; right; right; right; left | | right; right; right; right; right;
      right ]; try exact H; [ exact (S2 _ H) | ].
  right; right; right; right; right; left. exists id.
  exact (conj H1 (S1 _ _ H2)).
Qed.

Lemma okn_grow (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (a a' : acc) (x : node) :
  sub_sets Cn Cn' Un Un' (acc_next a) ->
  (acc_next a <= acc_next a')%positive ->
  okn Cn Un a x -> okn Cn' Un' a' x.
Proof.
  intros HS Hle (K1 & K2 & K3).
  destruct (same_below _ _ _ _ _ x HS K3) as [Q1 Q2].
  split; [ | split ].
  - intros (id & Hc). apply K1. exists id. exact (Q1 id Hc).
  - intros Hu. exact (K2 (Q2 Hu)).
  - exact (made_lt_mono x _ _ K3 Hle).
Qed.

Lemma all_good_grow (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (a a' : acc) :
  all_good Cn Un a -> sub_sets Cn Cn' Un Un' (acc_next a) ->
  acc_facts a' = acc_facts a -> acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  acc_code_deps a' = acc_code_deps a ->
  (acc_next a <= acc_next a')%positive ->
  (∀ x id, Cn' x id -> ∃ m, x = Node_made m ∧ (m < acc_next a')%positive) ->
  (∀ x, Un' x -> ∃ m, x = Node_made m ∧ (m < acc_next a')%positive) ->
  all_good Cn' Un' a'.
Proof.
  intros (H1 & H2 & H3 & H4 & _ & _) HS E1 E2 E3 E4 Hle HC HU.
  split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - intros g Hg. rewrite E1 in Hg. destruct (H1 g Hg) as (G1 & G2 & G3).
    unfold fgood. rewrite E1. split; [ | split ].
    + exact (goodC_grow _ _ _ _ _ g HS G3 G1).
    + exact (RA_sets_mono _ _ _ _ _ _ (proj1 HS) (proj1 (proj2 HS)) G2).
    + intros x Hx. exact (made_lt_mono x _ _ (G3 x Hx) Hle).
  - intros d Hd. rewrite E2 in Hd. destruct (H2 d Hd) as [K1 K2].
    exact (conj (okn_grow _ _ _ _ _ _ _ HS Hle K1)
             (okn_grow _ _ _ _ _ _ _ HS Hle K2)).
  - intros d Hd. rewrite E3 in Hd.
    exact (okn_grow _ _ _ _ _ _ _ HS Hle (H3 d Hd)).
  - intros id cd Hd x Hx. rewrite E4 in Hd.
    exact (okn_grow _ _ _ _ _ _ _ HS Hle (H4 id cd Hd x Hx)).
  - exact HC.
  - exact HU.
Qed.

Lemma all_good_extend (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (a a' : acc) (L : list fact) :
  all_good Cn Un a -> sub_sets Cn Cn' Un Un' (acc_next a) ->
  acc_facts a' = L ++ acc_facts a -> acc_apply_deps a' = acc_apply_deps a ->
  acc_closure_deps a' = acc_closure_deps a ->
  acc_code_deps a' = acc_code_deps a ->
  (acc_next a <= acc_next a')%positive ->
  (∀ x id, Cn' x id -> ∃ m, x = Node_made m ∧ (m < acc_next a')%positive) ->
  (∀ x, Un' x -> ∃ m, x = Node_made m ∧ (m < acc_next a')%positive) ->
  (∀ g, g ∈ L ->
     goodC Cn' Un' g ∧ RA Cn' Un' (acc_facts a') g
     ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (acc_next a')) ->
  all_good Cn' Un' a'.
Proof.
  intros H HS E1 E2 E3 E4 Hle HC HU HL.
  assert (G : all_good Cn' Un' {| acc_next := acc_next a';
                                  acc_facts := acc_facts a;
                                  acc_code_deps := acc_code_deps a;
                                  acc_apply_deps := acc_apply_deps a;
                                  acc_closure_deps := acc_closure_deps a;
                                  acc_symbols := acc_symbols a |})
    by (apply (all_good_grow Cn Cn' Un Un' a); try reflexivity; assumption).
  destruct G as (G1 & G2 & G3 & G4 & G5 & G6). cbn in G1, G2, G3, G4.
  split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - intros g Hg. rewrite E1 in Hg. apply in_app_or in Hg as [Hg | Hg];
      [ exact (HL g Hg) | ].
    destruct (G1 g Hg) as (K1 & K2 & K3). unfold fgood.
    split; [ exact K1 | split; [ | exact K3 ] ].
    apply (RA_mono _ _ (acc_facts a)); [ | exact K2 ].
    intros y Hy. rewrite E1. apply in_or_app. right. exact Hy.
  - intros d Hd. rewrite E2 in Hd. exact (G2 d Hd).
  - intros d Hd. rewrite E3 in Hd. exact (G3 d Hd).
  - intros id cd Hd. rewrite E4 in Hd. exact (G4 id cd Hd).
  - exact HC.
  - exact HU.
Qed.

Lemma note_simples_eq (l : list simple) :
  ∀ a, acc_facts (note_simples l a) = acc_facts a
       ∧ acc_next (note_simples l a) = acc_next a
       ∧ acc_apply_deps (note_simples l a) = acc_apply_deps a
       ∧ acc_closure_deps (note_simples l a) = acc_closure_deps a
       ∧ acc_code_deps (note_simples l a) = acc_code_deps a.
Proof.
  unfold note_simples. induction l as [ | s l IH]; intros a;
    [ repeat split | ].
  cbn [List.fold_left]. destruct (IH (note_simple s a)) as (E1 & E2 & E3 & E4 &
    E5).
  rewrite E1, E2, E3, E4, E5. destruct s; repeat split.
Qed.

Definition RApre (L : list fact) (env : traverse_env) (r : node) : Prop :=
  s_has_usage sol r = true ∨ r = top_ret ∨ Fact_any_usage r ∈ L
  ∨ (∃ b k, Fact_constructor b (Field_return_of_call k) r ∈ L)
  ∨ (∃ id, Fact_use (Node_code_id id) r ∈ L
           ∧ env_current_code_id env = Some id).

Lemma RApre_mono (L L' : list fact) (env : traverse_env) (r : node) :
  incl L L' -> RApre L env r -> RApre L' env r.
Proof.
  intros Hi [H | [H | [H | [(b & k & H) | (id & H1 & H2)]]]];
    [ left; exact H | right; left; exact H | right; right; left; exact (Hi _ H)
    | right; right; right; left; exists b, k; exact (Hi _ H) | ].
  right; right; right; right. exists id. exact (conj (Hi _ H1) H2).
Qed.

(* The nodes of the calls of the code that holds the current one, made in
   [lo, hi). *)
Definition cur_set (env : traverse_env) (lo hi : positive)
    (Cn : node -> code_id -> Prop) : node -> code_id -> Prop :=
  fun x id =>
    Cn x id
    ∨ (env_current_code_id env = Some id
       ∧ ∃ m, x = Node_made m ∧ (lo <= m)%positive ∧ (m < hi)%positive).

Lemma RA_of_pre (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (L : list fact) (env : traverse_env) (lo hi : positive) (r : node)
    (k : return_kind) (w : node) :
  RApre L env r ∨ Un r ->
  (∃ m, w = Node_made m ∧ (lo <= m)%positive ∧ (m < hi)%positive) ->
  RA (cur_set env lo hi Cn) Un L
    (Fact_accessor r (Field_return_of_call k) w).
Proof.
  intros [H | H] Hw; cbn [RA].
  - destruct H as [H | [H | [H | [H | (id & H1 & H2)]]]];
      [ left; exact H | right; left; exact H | right; right; left; exact H
      | right; right; right; left; exact H | ].
    right; right; right; right; right; left. exists id.
    split; [ exact H1 | right; split; [ exact H2 | exact Hw ] ].
  - right; right; right; right; left. exact H.
Qed.

Lemma ml_nm (x : node) (p : positive) : not_made x -> made_lt x p.
Proof. intros H m E. exfalso. exact (H m E). Qed.

Lemma ml_made (m p : positive) : (m < p)%positive -> made_lt (Node_made m) p.
Proof. intros H m' E. injection E as <-. exact H. Qed.

Lemma nm_simple (s : simple) : not_made (node_of_simple s).
Proof. intros m. destruct s; discriminate. Qed.

Ltac ml_tac :=
  first [ apply ml_nm; first [ apply nm_simple | intros ? ?; discriminate ]
        | apply ml_made; lia
        | eapply made_lt_mono; [ eassumption | lia ] ].

Lemma known_widget_eq (env : traverse_env) (ap : apply_expr)
    (rs : list node) (ex : node) (a : acc) :
  let n0 := acc_next a in
  let w := Node_made n0 in
  let cal := Node_made (Pos.succ n0) in
  let an := Node_made (Pos.succ (Pos.succ n0)) in
  fst (make_known_arity_apply_widget env ap rs ex a) = an
  ∧ acc_facts (snd (make_known_arity_apply_widget env ap rs ex a))
    = (match env_current_code_id env with
       | None => [Fact_alias w an]
       | Some id => [Fact_propagate (Node_code_id id) w an]
       end)
      ++ (map (fun '(i, s) => Fact_argument (node_of_simple s) i w)
            (indexed (ap_args ap))
          ++ map (fun '(i, r) =>
                    Fact_accessor r (Field_return_of_call (Normal i)) w)
               (indexed rs)
          ++ [Fact_accessor ex (Field_return_of_call Exn) w;
              Fact_accessor cal Field_code_id_of_call_witness w;
              Fact_any_usage cal])
      ++ acc_facts a
  ∧ acc_apply_deps (snd (make_known_arity_apply_widget env ap rs ex a))
    = acc_apply_deps a
  ∧ acc_closure_deps (snd (make_known_arity_apply_widget env ap rs ex a))
    = acc_closure_deps a
  ∧ acc_code_deps (snd (make_known_arity_apply_widget env ap rs ex a))
    = acc_code_deps a
  ∧ acc_next (snd (make_known_arity_apply_widget env ap rs ex a))
    = Pos.succ (Pos.succ (Pos.succ n0)).
Proof.
  cbv zeta. unfold make_known_arity_apply_widget. cbn [fresh fst snd].
  match goal with
  | |- context [note_simples ?l ?b] =>
    destruct (note_simples_eq l b) as (E1 & E2 & E3 & E4 & E5);
    set (c := note_simples l b) in *
  end.
  cbn [acc_facts acc_next acc_apply_deps acc_closure_deps acc_code_deps]
    in E1, E2, E3, E4, E5.
  unfold cond_alias. destruct (env_current_code_id env);
    cbn [fst snd add_fact add_facts acc_facts acc_next acc_apply_deps
      acc_closure_deps acc_code_deps];
    rewrite E1, E2, E3, E4, E5; repeat split.
Qed.

Lemma sets_below (Cn : node -> code_id -> Prop) (Un : node -> Prop) (a : acc)
    (m : positive) :
  all_good Cn Un a -> (acc_next a <= m)%positive ->
  (∀ id, ~ Cn (Node_made m) id) ∧ ~ Un (Node_made m).
Proof.
  intros (_ & _ & _ & _ & HC & HU) Hm. split.
  - intros id Hc. destruct (HC _ id Hc) as (m' & E & Hlt). injection E as <-.
    lia.
  - intros Hu. destruct (HU _ Hu) as (m' & E & Hlt). injection E as <-. lia.
Qed.

Lemma sub_cur (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (env : traverse_env) (lo hi : positive) :
  sub_sets Cn (cur_set env lo hi Cn) Un Un lo.
Proof.
  split; [ intros x id Hc; left; exact Hc | split; [ intros x Hu; exact Hu | ]
    ].
  split; [ | intros x Hu; left; exact Hu ].
  intros x id [Hc | (_ & m & -> & Hm1 & _)]; [ left; exact Hc | right ].
  exists m. split; [ reflexivity | exact Hm1 ].
Qed.

Lemma cur_bounds (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (env : traverse_env) (lo hi : positive) (a : acc) (p : positive) :
  all_good Cn Un a -> (acc_next a <= p)%positive -> (hi <= p)%positive ->
  (∀ x id, cur_set env lo hi Cn x id ->
     ∃ m, x = Node_made m ∧ (m < p)%positive)
  ∧ (∀ x, Un x -> ∃ m, x = Node_made m ∧ (m < p)%positive).
Proof.
  intros (_ & _ & _ & _ & HC & HU) H1 H2. split.
  - intros x id [Hc | (_ & m & -> & Hm1 & Hm2)].
    + destruct (HC x id Hc) as (m & -> & Hm). exists m.
      split; [ reflexivity | lia ].
    + exists m. split; [ reflexivity | lia ].
  - intros x Hu. destruct (HU x Hu) as (m & -> & Hm). exists m.
    split; [ reflexivity | lia ].
Qed.

(* A node made before [lo] or not made is in the new set only if it was
   in the old one. *)
Lemma cur_old (Cn : node -> code_id -> Prop) (env : traverse_env)
    (lo hi : positive) (x : node) (id : code_id) :
  made_lt x lo -> cur_set env lo hi Cn x id -> Cn x id.
Proof.
  intros Hx [Hc | (_ & m & -> & Hm1 & _)]; [ exact Hc | ].
  specialize (Hx m eq_refl). lia.
Qed.

Lemma known_step (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (env : traverse_env) (ap : apply_expr) (rs : list node) (ex : node)
    (a : acc) :
  all_good Cn Un a ->
  (∀ r, r ∈ rs ->
     ~ cnode Cn r ∧ made_lt r (acc_next a) ∧ RApre (acc_facts a) env r) ->
  ~ cnode Cn ex -> made_lt ex (acc_next a) ->
  RApre (acc_facts a) env ex ∨ Un ex ->
  let Cn' := cur_set env (acc_next a) (Pos.succ (acc_next a)) Cn in
  let a' := snd (make_known_arity_apply_widget env ap rs ex a) in
  all_good Cn' Un a'
  ∧ okn Cn' Un a' (fst (make_known_arity_apply_widget env ap rs ex a))
  ∧ sub_sets Cn Cn' Un Un (acc_next a)
  ∧ (acc_next a <= acc_next a')%positive
  ∧ incl (acc_facts a) (acc_facts a').
Proof.
  intros H Hrs Hx1 Hx2 Hx3 Cn' a'.
  destruct (known_widget_eq env ap rs ex a) as (Ef & EF & EA & EL & EC & EN).
  cbv zeta in Ef, EF, EN. fold a' in Ef, EF, EA, EL, EC, EN.
  set (n0 := acc_next a) in *.
  assert (HS : sub_sets Cn Cn' Un Un n0) by apply sub_cur.
  assert (Hinc : incl (acc_facts a) (acc_facts a')).
  { intros y Hy. rewrite EF. apply in_or_app. right. apply in_or_app.
    right. exact Hy. }
  assert (Nb : ∀ m, (n0 <= m)%positive ->
            (∀ id, ~ Cn (Node_made m) id) ∧ ~ Un (Node_made m))
    by (intros m Hm; exact (sets_below Cn Un a m H Hm)).
  destruct (Nb n0 (Pos.le_refl _)) as [Nw Uw].
  destruct (Nb (Pos.succ n0) ltac:(lia)) as [Nc Uc].
  destruct (Nb (Pos.succ (Pos.succ n0)) ltac:(lia)) as [Nn Un_].
  assert (Rw : ∃ m, Node_made n0 = Node_made m ∧ (n0 <= m)%positive
                    ∧ (m < Pos.succ n0)%positive)
    by (exists n0; split; [ reflexivity | lia ]).
  assert (Cc : ∀ id, ~ Cn' (Node_made (Pos.succ n0)) id).
  { intros id [Hc | (_ & m & E & _ & Hm2)]; [ exact (Nc id Hc) | ].
    injection E as <-. lia. }
  assert (Cn_ : ∀ id, ~ Cn' (Node_made (Pos.succ (Pos.succ n0))) id).
  { intros id [Hc | (_ & m & E & _ & Hm2)]; [ exact (Nn id Hc) | ].
    injection E as <-. lia. }
  assert (Cold : ∀ x, ~ cnode Cn x -> made_lt x n0 -> ∀ id, ~ Cn' x id)
    by (intros x Hx Hl id Hc; apply Hx; exists id;
        exact (cur_old Cn env _ _ x id Hl Hc)).
  destruct (cur_bounds Cn Un env n0 (Pos.succ n0) a (acc_next a') H
              ltac:(rewrite EN; lia) ltac:(rewrite EN; lia)) as [B1 B2].
  split; [ | split; [ | split; [ exact HS | split; [ rewrite EN; lia
                                                  | exact Hinc ] ] ] ].
  - rewrite app_assoc in EF.
    apply (all_good_extend Cn Cn' Un Un a a' _ H HS EF EA EL EC);
      [ rewrite EN; lia | exact B1 | exact B2 | ].
    intros g Hg. apply in_app_or in Hg as [Hg | Hg].
    + destruct (env_current_code_id env) as [c | ] eqn:Ec;
        destruct Hg as [<- | []].
      * split; [ | split; [ exact I | ] ].
        -- split; [ | exact Un_ ].
           intros id [Hc | (Hid & _)]; [ exfalso; exact (Nw id Hc) | ].
           rewrite Ec in Hid. injection Hid as ->. reflexivity.
        -- intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
           destruct Hy as [<- | [<- | [<- | []]]]; ml_tac.
      * split; [ | split; [ exact I | ] ].
        -- split; [ | exact Un_ ].
           intros (id & [Hc | (Hid & _)]); [ exact (Nw id Hc) | ].
           rewrite Ec in Hid. discriminate Hid.
        -- intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
           destruct Hy as [<- | [<- | []]]; ml_tac.
    + apply in_app_or in Hg as [Hg | Hg]; [ | apply in_app_or in Hg as [Hg |
      Hg] ].
      * apply in_map_iff in Hg as ([i s] & <- & _).
        split; [ | split; [ exact I | ] ].
        -- split; [ | exact Uw ]. intros Hu.
           destruct (proj2 (proj2 (proj2 (proj2 (proj2 H)))) _ Hu)
             as (m & E & _).
           destruct s; discriminate E.
        -- intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
           destruct Hy as [<- | [<- | []]]; ml_tac.
      * apply in_map_iff in Hg as ([i r] & <- & Hin).
        destruct (Hrs r (in_combine_r _ _ _ _ Hin)) as (R1 & R2 & R3).
        split; [ | split ].
        -- split; [ | exact Uw ]. intros id Hc. exfalso.
           exact (Cold r R1 R2 id Hc).
        -- apply RA_of_pre; [ left; exact (RApre_mono _ _ _ _ Hinc R3)
                            | exact Rw ].
        -- intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
           destruct Hy as [<- | [<- | []]];
             [ eapply made_lt_mono; [ exact R2 | lia ] | ml_tac ].
      * destruct Hg as [<- | [<- | [<- | []]]].
        -- split; [ | split ].
           ++ split; [ | exact Uw ]. intros id Hc. exfalso.
              exact (Cold ex Hx1 Hx2 id Hc).
           ++ apply RA_of_pre; [ | exact Rw ].
              destruct Hx3 as [Hx3 | Hx3]; [ left | right; exact Hx3 ].
              exact (RApre_mono _ _ _ _ Hinc Hx3).
           ++ intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
              destruct Hy as [<- | [<- | []]];
                [ eapply made_lt_mono; [ exact Hx2 | lia ] | ml_tac ].
        -- split; [ | split; [ exact I | ] ].
           ++ split; [ | exact Uw ]. intros id Hc. exfalso. exact (Cc id Hc).
           ++ intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
              destruct Hy as [<- | [<- | []]]; ml_tac.
        -- split; [ exact I | split; [ exact I | ] ].
           intros y Hy. cbn [CH.nodes_of] in Hy. rewrite EN.
           destruct Hy as [<- | []]; ml_tac.
  - rewrite Ef. split; [ intros (id & Hc); exact (Cn_ id Hc) | ].
    split; [ exact Un_ | rewrite EN; ml_tac ].
Qed.

Lemma unknown_deps_spec (ret : list node) (exn cal : node) :
  ∀ (l : list (list simple * node)) (a : acc),
  ∃ L,
    acc_facts (unknown_arity_apply_deps ret exn cal l a) = L ++ acc_facts a
    ∧ acc_apply_deps (unknown_arity_apply_deps ret exn cal l a)
      = acc_apply_deps a
    ∧ acc_closure_deps (unknown_arity_apply_deps ret exn cal l a)
      = acc_closure_deps a
    ∧ acc_code_deps (unknown_arity_apply_deps ret exn cal l a)
      = acc_code_deps a
    ∧ (acc_next a <= acc_next (unknown_arity_apply_deps ret exn cal l
      a))%positive
    ∧ (∀ w, w ∈ map snd l ->
         Fact_accessor cal Field_code_id_of_call_witness w ∈ L)
    ∧ ∀ g, g ∈ L ->
       (∃ s i w, g = Fact_argument (node_of_simple s) i w ∧ w ∈ map snd l)
       ∨ (∃ w, g = Fact_accessor exn (Field_return_of_call Exn) w
               ∧ w ∈ map snd l)
       ∨ (∃ w, g = Fact_accessor cal Field_code_id_of_call_witness w
               ∧ w ∈ map snd l)
       ∨ (∃ r i w, g = Fact_accessor r (Field_return_of_call (Normal i)) w
                   ∧ r ∈ ret ∧ w ∈ map snd l)
       ∨ (∃ m w nw, (acc_next a <= m)%positive
                    ∧ (m < acc_next (unknown_arity_apply_deps ret exn cal l
                      a))%positive
                    ∧ g = Fact_accessor (Node_made m)
                            (Field_return_of_call (Normal 0)) w
                    ∧ w ∈ map snd l ∧ nw ∈ map snd l
                    ∧ Fact_accessor nw
                        (Field_call_witness Unknown_arity_code_pointer)
                        (Node_made m) ∈ L)
       ∨ (∃ m nw, (acc_next a <= m)%positive
                  ∧ (m < acc_next (unknown_arity_apply_deps ret exn cal l
                    a))%positive
                  ∧ g = Fact_accessor nw
                          (Field_call_witness Unknown_arity_code_pointer)
                          (Node_made m)
                  ∧ nw ∈ map snd l).
Proof.
  induction l as [ | [first w] rest IH]; intros a.
  - exists []. cbn. repeat split; try lia; intros ? [].
  - cbn [unknown_arity_apply_deps].
    set (L1 := map (fun '(i, s) => Fact_argument (node_of_simple s) i w)
                 (indexed first)
               ++ [Fact_accessor exn (Field_return_of_call Exn) w;
                   Fact_accessor cal Field_code_id_of_call_witness w]).
    assert (K1 : ∀ g, g ∈ L1 ->
              (∃ s i w', g = Fact_argument (node_of_simple s) i w'
                         ∧ w' ∈ map snd ((first, w) :: rest))
              ∨ (∃ w', g = Fact_accessor exn (Field_return_of_call Exn) w'
                       ∧ w' ∈ map snd ((first, w) :: rest))
              ∨ (∃ w', g = Fact_accessor cal Field_code_id_of_call_witness w'
                       ∧ w' ∈ map snd ((first, w) :: rest))).
    { intros g Hg. unfold L1 in Hg. apply in_app_or in Hg as [Hg | Hg].
      - apply in_map_iff in Hg as ([i s] & <- & _). left.
        exists s, i, w. split; [ reflexivity | left; reflexivity ].
      - destruct Hg as [<- | [<- | []]]; [ right; left | right; right ];
          exists w; (split; [ reflexivity | left; reflexivity ]). }
    assert (C1 : Fact_accessor cal Field_code_id_of_call_witness w ∈ L1)
      by (unfold L1; apply in_or_app; right; right; left; reflexivity).
    destruct rest as [ | [f' nw] rest'].
    + set (L2 := map (fun '(i, r) =>
                        Fact_accessor r (Field_return_of_call (Normal i)) w)
                   (indexed ret)).
      exists (L2 ++ L1). cbn [add_facts acc_facts acc_code_deps acc_next
        acc_apply_deps acc_closure_deps].
      rewrite <- app_assoc.
      split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ]
        ].
      split; [ reflexivity | split; [ lia | split ] ].
      * intros w' [<- | []]. apply in_or_app. right. exact C1.
      * intros g Hg. apply in_app_or in Hg as [Hg | Hg].
        -- apply in_map_iff in Hg as ([i r] & <- & Hr).
           right; right; right; left. exists r, i, w.
           split; [ reflexivity | split; [ exact (in_combine_r _ _ _ _ Hr)
                                         | left; reflexivity ] ].
        -- destruct (K1 g Hg) as [H | [H | H]];
             [ left; exact H | right; left; exact H | right; right; left;
                                                      exact H ].
    + destruct (fresh (add_facts L1 a)) as [v a2] eqn:Ev.
      assert (Hv : v = Node_made (acc_next a)
                   ∧ acc_next a2 = Pos.succ (acc_next a)
                   ∧ acc_facts a2 = L1 ++ acc_facts a
                   ∧ acc_code_deps a2 = acc_code_deps a
                   ∧ acc_apply_deps a2 = acc_apply_deps a
                   ∧ acc_closure_deps a2 = acc_closure_deps a).
      { unfold fresh in Ev. injection Ev as <- <-. cbn. repeat split. }
      destruct Hv as (-> & Hn2 & Hf2 & Hc2 & Ha2 & Hl2).
      set (L2 := [Fact_accessor (Node_made (acc_next a))
                    (Field_return_of_call (Normal 0)) w;
                  Fact_accessor nw
                    (Field_call_witness Unknown_arity_code_pointer)
                    (Node_made (acc_next a))]).
      set (a3 := add_facts L2 a2).
      destruct (IH a3) as (L3 & E3 & Ea3 & El3 & Ec3 & Hn3 & Hw3 & Hx3).
      exists (L3 ++ L2 ++ L1).
      rewrite E3, Ec3, Ea3, El3. cbn [a3 add_facts acc_facts acc_code_deps
        acc_apply_deps acc_closure_deps acc_next] in *.
      rewrite Hf2, Hc2, Ha2, Hl2.
      rewrite !app_assoc.
      split; [ reflexivity | split; [ reflexivity | split; [ reflexivity | ] ]
        ].
      split; [ reflexivity | split; [ lia | split ] ].
      * intros w' [<- | Hw']; [ | rewrite <- !app_assoc; apply in_or_app;
                                  left; exact (Hw3 w' Hw') ].
        rewrite <- !app_assoc. apply in_or_app. right. apply in_or_app. right.
        exact C1.
      * intros g Hg. rewrite <- !app_assoc in Hg.
        apply in_app_or in Hg as [Hg | Hg].
        -- destruct (Hx3 g Hg) as [(s & i & w' & E & Hw') | [(w' & E & Hw')
             | [(w' & E & Hw') | [(r & i & w' & E & Hr & Hw')
             | [(m & w' & nw' & M1 & M2 & E & Hw' & Hnw' & Hin)
             | (m & nw' & M1 & M2 & E & Hnw')]]]]].
           ++ left. exists s, i, w'. split; [ exact E | right; exact Hw' ].
           ++ right; left. exists w'. split; [ exact E | right; exact Hw' ].
           ++ right; right; left. exists w'. split; [ exact E | right; exact
             Hw' ].
           ++ right; right; right; left. exists r, i, w'.
              split; [ exact E | split; [ exact Hr | right; exact Hw' ] ].
           ++ right; right; right; right; left. exists m, w', nw'.
              split; [ lia | split; [ lia | split; [ exact E | ] ] ].
              split; [ right; exact Hw' | split; [ right; exact Hnw' | ] ].
              rewrite <- !app_assoc. apply in_or_app. left. exact Hin.
           ++ right; right; right; right; right. exists m, nw'.
              split; [ lia | split; [ lia | split; [ exact E | right;
                                                     exact Hnw' ] ] ].
        -- apply in_app_or in Hg as [Hg | Hg].
           ++ destruct Hg as [<- | [<- | []]].
              ** right; right; right; right; left.
                 exists (acc_next a), w, nw.
                 split; [ lia | split; [ lia | split; [ reflexivity | ] ] ].
                 split; [ left; reflexivity | split;
                          [ right; left; reflexivity | ] ].
                 rewrite <- !app_assoc. apply in_or_app. right.
                 apply in_or_app. left. right. left. reflexivity.
              ** right; right; right; right; right.
                 exists (acc_next a), nw.
                 split; [ lia | split; [ lia | split; [ reflexivity
                                                     | right; left;
                                                       reflexivity ] ] ].
           ++ destruct (K1 g Hg) as [(s & i & w' & E & Hw') | [(w' & E & Hw')
                | (w' & E & Hw')]].
              ** left. exists s, i, w'. exact (conj E Hw').
              ** right; left. exists w'. exact (conj E Hw').
              ** right; right; left. exists w'. exact (conj E Hw').
Qed.

Lemma unknown_step (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (env : traverse_env) (ap : apply_expr) (rs : list node) (ex : node)
    (a : acc) :
  all_good Cn Un a ->
  (∀ r, r ∈ rs ->
     ~ cnode Cn r ∧ made_lt r (acc_next a) ∧ RApre (acc_facts a) env r) ->
  ~ cnode Cn ex -> made_lt ex (acc_next a) ->
  RApre (acc_facts a) env ex ∨ Un ex ->
  ∃ hi,
    all_good (cur_set env (Pos.succ (acc_next a)) hi Cn) Un
      (snd (make_unknown_arity_apply_widget env ap rs ex a))
    ∧ okn (cur_set env (Pos.succ (acc_next a)) hi Cn) Un
        (snd (make_unknown_arity_apply_widget env ap rs ex a))
        (fst (make_unknown_arity_apply_widget env ap rs ex a))
    ∧ sub_sets Cn (cur_set env (Pos.succ (acc_next a)) hi Cn) Un Un
        (acc_next a)
    ∧ (acc_next a <= acc_next (snd (make_unknown_arity_apply_widget env ap rs
                                     ex a)))%positive
    ∧ incl (acc_facts a)
        (acc_facts (snd (make_unknown_arity_apply_widget env ap rs ex a))).
Proof.
  intros H Hrs Hx1 Hx2 Hx3. unfold make_unknown_arity_apply_widget.
  set (n0 := acc_next a) in *.
  destruct (fresh a) as [cal a1] eqn:F1.
  assert (E1 : cal = Node_made n0 ∧ acc_next a1 = Pos.succ n0
               ∧ acc_facts a1 = acc_facts a ∧ acc_code_deps a1 = acc_code_deps a
               ∧ acc_apply_deps a1 = acc_apply_deps a
               ∧ acc_closure_deps a1 = acc_closure_deps a).
  { unfold fresh in F1. injection F1 as <- <-. repeat split. }
  destruct E1 as (-> & N1 & Fa1 & Ca1 & Aa1 & La1).
  set (b1 := add_fact (Fact_any_usage (Node_made n0)) a1).
  set (groups := at_least_one_group _).
  pose proof (FlambdaReaperLeastProofs.AutoWidgets.fresh_list_spec
                (length groups) b1) as (FW & CW & AW' & LW & NW & XW).
  destruct (fresh_list (length groups) b1) as [ws a2] eqn:F2.
  cbn [fst snd] in FW, CW, AW', LW, NW, XW.
  set (c1 := note_simples (ap_args ap) a2).
  destruct (note_simples_eq (ap_args ap) a2) as (G1 & G2 & G3 & G4 & G5).
  fold c1 in G1, G2, G3, G4, G5.
  destruct (unknown_deps_spec rs ex (Node_made n0) (combine groups ws) c1)
    as (L & DF & DA & DL & DC & DN & DW & DX).
  set (d := unknown_arity_apply_deps rs ex (Node_made n0) (combine groups ws)
              c1) in *.
  destruct (fresh d) as [an d1] eqn:F3.
  assert (E3 : an = Node_made (acc_next d) ∧ acc_next d1 = Pos.succ (acc_next d)
               ∧ acc_facts d1 = acc_facts d ∧ acc_code_deps d1 = acc_code_deps d
               ∧ acc_apply_deps d1 = acc_apply_deps d
               ∧ acc_closure_deps d1 = acc_closure_deps d).
  { unfold fresh in F3. injection F3 as <- <-. repeat split. }
  destruct E3 as (-> & N3 & Fd1 & Cd1 & Ad1 & Ld1).
  cbn [b1 add_fact add_facts acc_next acc_facts acc_code_deps acc_apply_deps
    acc_closure_deps] in FW, CW, AW', LW, NW, XW.
  exists (acc_next d).
  set (hi := acc_next d) in *.
  set (Cn' := cur_set env (Pos.succ n0) hi Cn).
  assert (HS : sub_sets Cn Cn' Un Un n0).
  { pose proof (sub_cur Cn Un env (Pos.succ n0) hi) as (S1 & S2 & S3 & S4).
    split; [ exact S1 | split; [ exact S2 | split; [ | intros x Hu;
                                                     left; exact Hu ] ] ].
    intros x id Hc. destruct (S3 x id Hc) as [Hc' | (m & -> & Hm)];
      [ left; exact Hc' | right; exists m; split; [ reflexivity | lia ] ]. }
  assert (Nb : ∀ m, (n0 <= m)%positive ->
            (∀ id, ~ Cn (Node_made m) id) ∧ ~ Un (Node_made m))
    by (intros m Hm; exact (sets_below Cn Un a m H Hm)).
  assert (Hws : ∀ w, w ∈ map snd (combine groups ws) ->
            ∃ m, w = Node_made m ∧ (Pos.succ n0 <= m)%positive
                 ∧ (m < hi)%positive).
  { intros w Hw. apply in_map_iff in Hw as ([g w'] & <- & Hin).
    destruct (XW w' (in_combine_r _ _ _ _ Hin)) as (m & -> & Hm1 & Hm2).
    exists m. split; [ reflexivity | ].
    rewrite N1 in Hm1. (try rewrite G2 in DN); lia. }
  assert (Hold : ∀ x, ~ cnode Cn x -> made_lt x n0 -> ∀ id, ~ Cn' x id)
    by (intros x Hx Hl id Hc; apply Hx; exists id;
        exact (cur_old Cn env _ _ x id
                 (made_lt_mono x n0 (Pos.succ n0) Hl ltac:(lia)) Hc)).
  assert (Nr : ∀ m, (n0 <= m)%positive -> ~ Un (Node_made m))
    by (intros m Hm; exact (proj2 (Nb m Hm))).
  assert (Cin : ∀ m id, (Pos.succ n0 <= m)%positive -> (m < hi)%positive ->
            env_current_code_id env = Some id -> Cn' (Node_made m) id)
    by (intros m id Hm1 Hm2 Hid; right; split;
        [ exact Hid | exists m; split; [ reflexivity | split; assumption ] ]).
  destruct (cur_bounds Cn Un env (Pos.succ n0) hi a (Pos.succ hi) H
              ltac:((try rewrite G2 in DN); lia) ltac:(lia)) as [B1 B2].
  assert (Hinc0 : acc_facts d1 = L ++ Fact_any_usage (Node_made n0)
                                      :: acc_facts a).
  { rewrite Fd1, DF, G1, FW. cbn. rewrite Fa1. reflexivity. }
  (* Each node of a new fact is made before [Pos.succ hi] or is not made. *)
  assert (ML : ∀ x, x ∈ map snd (combine groups ws) ->
             made_lt x (Pos.succ hi)).
  { intros x Hx. destruct (Hws x Hx) as (m & -> & _ & Hm). apply ml_made.
    lia. }
  assert (Gnew : ∀ g, g ∈ L ++ [Fact_any_usage (Node_made n0)] ->
            goodC Cn' Un g
            ∧ (∀ L', incl (L ++ Fact_any_usage (Node_made n0) :: acc_facts a)
                        L' -> RA Cn' Un L' g)
            ∧ ∀ x, x ∈ CH.nodes_of g -> made_lt x (Pos.succ hi)).
  { intros g Hg. apply in_app_or in Hg as [Hg | [<- | []]].
    2: { split; [ exact I | split; [ intros; exact I | ] ].
         intros y [<- | []]. apply ml_made. (try rewrite G2 in DN); lia. }
    destruct (DX g Hg) as [(s & i & w & -> & Hw) | [(w & -> & Hw)
      | [(w & -> & Hw) | [(r & i & w & -> & Hr & Hw)
      | [(m & w & nw & M1 & M2 & -> & Hw & Hnw & Hin)
      | (m & nw & M1 & M2 & -> & Hnw)]]]]].
    - destruct (Hws w Hw) as (k & -> & K1 & K2).
      split; [ split; [ | apply Nr; lia ] | split; [ intros; exact I | ] ].
      + intros Hu. destruct (proj2 (proj2 (proj2 (proj2 (proj2 H)))) _ Hu)
          as (m & E & _). destruct s; discriminate E.
      + intros y Hy. destruct Hy as [<- | [<- | []]]; [ ml_tac | ].
        apply ml_made. lia.
    - destruct (Hws w Hw) as (k & -> & K1 & K2).
      split; [ split; [ | apply Nr; lia ] | split ].
      + intros id Hc. exfalso. exact (Hold ex Hx1 Hx2 id Hc).
      + intros L' HL'. apply RA_of_pre.
        * destruct Hx3 as [Hx3 | Hx3]; [ left | right; exact Hx3 ].
          apply (RApre_mono (acc_facts a)); [ | exact Hx3 ].
          intros y Hy. apply HL'. apply in_or_app. right. right. exact Hy.
        * exists k. split; [ reflexivity | split; assumption ].
      + intros y Hy. destruct Hy as [<- | [<- | []]];
          [ eapply made_lt_mono; [ exact Hx2 | lia ] | apply ml_made; lia ].
    - destruct (Hws w Hw) as (k & -> & K1 & K2).
      split; [ split; [ | apply Nr; lia ] | split; [ intros; exact I | ] ].
      + intros id [Hc | (_ & m & E & Hm1 & _)];
          [ exfalso; exact (proj1 (Nb n0 ltac:(lia)) id Hc) | ].
        injection E as <-. lia.
      + intros y Hy. destruct Hy as [<- | [<- | []]]; apply ml_made; lia.
    - destruct (Hws w Hw) as (k & -> & K1 & K2).
      destruct (Hrs r Hr) as (R1 & R2 & R3).
      split; [ split; [ | apply Nr; lia ] | split ].
      + intros id Hc. exfalso. exact (Hold r R1 R2 id Hc).
      + intros L' HL'. apply RA_of_pre.
        * left. apply (RApre_mono (acc_facts a)); [ | exact R3 ].
          intros y Hy. apply HL'. apply in_or_app. right. right. exact Hy.
        * exists k. split; [ reflexivity | split; assumption ].
      + intros y Hy. destruct Hy as [<- | [<- | []]];
          [ eapply made_lt_mono; [ exact R2 | lia ] | apply ml_made; lia ].
    - destruct (Hws w Hw) as (k & -> & K1 & K2).
      rewrite G2 in M1. rewrite N1 in NW.
      split; [ split; [ | apply Nr; lia ] | split ].
      + intros id [Hc | (Hid & _)];
          [ exfalso; exact (proj1 (Nb m ltac:(lia)) id Hc) | ].
        apply Cin; [ exact K1 | exact K2 | exact Hid ].
      + intros L' HL'. cbn [RA]. right; right; right; right; right; right.
        exists (Node_made n0), nw.
        split; [ apply HL'; apply in_or_app; right; left; reflexivity | ].
        split; [ apply HL'; apply in_or_app; left; exact (DW nw Hnw) | ].
        apply HL'. apply in_or_app. left. exact Hin.
      + intros y Hy. destruct Hy as [<- | [<- | []]]; apply ml_made; lia.
    - destruct (Hws nw Hnw) as (k & -> & K1 & K2).
      rewrite G2 in M1. rewrite N1 in NW.
      split; [ split; [ | apply Nr; lia ] | split; [ intros; exact I | ] ].
      + intros id [Hc | (Hid & _)];
          [ exfalso; exact (proj1 (Nb k ltac:(lia)) id Hc) | ].
        apply Cin; [ lia | lia | exact Hid ].
      + intros y Hy. destruct Hy as [<- | [<- | []]]; apply ml_made; lia. }
  assert (Hokn : okn Cn' Un d1 (Node_made hi)).
  { split; [ | split ].
    - intros (id & [Hc | (_ & m & E & _ & Hm)]);
        [ exact (proj1 (Nb hi ltac:((try rewrite G2 in DN); lia)) id Hc) | ].
      injection E as <-. lia.
    - apply Nr. (try rewrite G2 in DN); lia.
    - apply ml_made. rewrite N3. lia. }
  destruct ws as [ | first ws'].
  - cbn [fst snd]. split; [ | split; [ exact Hokn | split; [ exact HS | ] ] ].
    + apply (all_good_extend Cn Cn' Un Un a d1
               (L ++ [Fact_any_usage (Node_made n0)]) H HS);
        [ rewrite Hinc0, <- app_assoc; reflexivity
        | rewrite Ad1, DA, G3, AW'; cbn; exact Aa1
        | rewrite Ld1, DL, G4, LW; cbn; exact La1
        | rewrite Cd1, DC, G5, CW; cbn; exact Ca1
        | rewrite N3; (try rewrite G2 in DN); lia
        | rewrite N3; exact B1
        | rewrite N3; exact B2 | ].
      intros g Hg. destruct (Gnew g Hg) as (K1 & K2 & K3).
      split; [ exact K1 | split; [ apply K2; rewrite Hinc0;
                                   intros y Hy; exact Hy | ] ].
      rewrite N3. exact K3.
    + split; [ rewrite N3; (try rewrite G2 in DN); lia | ].
      rewrite Hinc0. intros y Hy. apply in_or_app. right. right. exact Hy.
  - set (X := match env_current_code_id env with
              | None => [Fact_alias first (Node_made hi)]
              | Some id => [Fact_propagate (Node_code_id id) first (Node_made
                hi)]
              end).
    assert (EX : acc_facts (cond_alias env (Node_made hi) first d1)
                 = X ++ acc_facts d1 ∧ acc_next (cond_alias env (Node_made hi)
                   first d1) = acc_next d1
                 ∧ acc_apply_deps (cond_alias env (Node_made hi) first d1) =
                   acc_apply_deps d1
                 ∧ acc_closure_deps (cond_alias env (Node_made hi) first d1) =
                   acc_closure_deps d1
                 ∧ acc_code_deps (cond_alias env (Node_made hi) first d1) =
                   acc_code_deps d1).
    { unfold cond_alias, X. destruct (env_current_code_id env); repeat split. }
    destruct EX as (EX1 & EX2 & EX3 & EX4 & EX5).
    cbn [fst snd]. split; [ | split; [ unfold okn; rewrite EX2; exact Hokn
                                     | split; [ exact HS | ] ] ].
    + destruct (XW first (or_introl eq_refl)) as (k & Ef & K1 & K2).
      rewrite N1 in K1. rewrite G2 in DN.
      apply (all_good_extend Cn Cn' Un Un a _
               (X ++ L ++ [Fact_any_usage (Node_made n0)]) H HS);
        [ rewrite EX1, Hinc0, <- !app_assoc; reflexivity
        | rewrite EX3, Ad1, DA, G3, AW'; cbn; exact Aa1
        | rewrite EX4, Ld1, DL, G4, LW; cbn; exact La1
        | rewrite EX5, Cd1, DC, G5, CW; cbn; exact Ca1
        | rewrite EX2, N3; (try rewrite G2 in DN); lia
        | rewrite EX2, N3; exact B1
        | rewrite EX2, N3; exact B2 | ].
      intros g Hg. apply in_app_or in Hg as [Hg | Hg].
      * unfold X in Hg. rewrite Ef in Hg, EX2 |- *.
        destruct (env_current_code_id env) as [c | ] eqn:Ec;
          destruct Hg as [<- | []].
        -- split; [ | split; [ exact I | ] ].
           ++ split; [ | apply Nr; (try rewrite G2 in DN); lia ].
              intros id [Hc | (Hid & _)];
                [ exfalso; exact (proj1 (Nb k ltac:(lia)) id Hc) | ].
              rewrite Ec in Hid. injection Hid as ->. reflexivity.
           ++ intros y Hy. rewrite EX2, N3.
              destruct Hy as [<- | [<- | [<- | []]]];
                [ ml_tac | apply ml_made; lia | apply ml_made; lia ].
        -- split; [ | split; [ exact I | ] ].
           ++ split; [ | apply Nr; (try rewrite G2 in DN); lia ].
              intros (id & [Hc | (Hid & _)]);
                [ exact (proj1 (Nb k ltac:(lia)) id Hc)
                | rewrite Ec in Hid; discriminate Hid ].
           ++ intros y Hy. rewrite EX2, N3.
              destruct Hy as [<- | [<- | []]]; apply ml_made; lia.
      * destruct (Gnew g Hg) as (K1' & K2' & K3').
        split; [ exact K1' | split; [ | rewrite EX2, N3; exact K3' ] ].
        apply K2'. rewrite EX1, Hinc0. intros y Hy. apply in_or_app.
        right. exact Hy.
    + split; [ rewrite EX2, N3; (try rewrite G2 in DN); lia | ].
      rewrite EX1, Hinc0. intros y Hy. apply in_or_app. right.
      apply in_or_app. right. right. exact Hy.
Qed.

(* ======================================================================== *)
(* The masks of the handlers                                                *)
(* ======================================================================== *)

Lemma kept_all (fb : variable -> bool) :
  ∀ l : list (variable * flambda_kind),
    forallb (fun '(_, kind) => value_or_naked kind) l = true ->
    forallb (fun keep => keep)
      (map (fun '(x, kind) => is_var_used sol x kind || fb x) l) = true ->
    ∀ x kind, (x, kind) ∈ l ->
      s_has_usage sol (Node_variable x) = true ∨ fb x = true.
Proof.
  induction l as [ | [y k] l IH]; intros Hv Hk x kind Hin; [ destruct Hin | ].
  cbn in Hv, Hk. apply andb_true_iff in Hv as [Hv1 Hv2].
  apply andb_true_iff in Hk as [Hk1 Hk2].
  destruct Hin as [E | Hin]; [ injection E as -> -> | exact (IH Hv2 Hk2 x kind
    Hin) ].
  apply orb_true_iff in Hk1 as [Hk1 | Hk1]; [ left | right; exact Hk1 ].
  unfold is_var_used in Hk1. destruct kind; cbn in Hv1;
    first [ discriminate Hv1 | exact Hk1 ].
Qed.

Lemma with_kinds_in (params : list variable) :
  ∀ kinds x, x ∈ params -> ∃ kind, (x, kind) ∈ with_kinds params kinds.
Proof.
  induction params as [ | p ps IH]; intros kinds x Hx; [ destruct Hx | ].
  destruct kinds as [ | k ks]; cbn [with_kinds].
  - destruct Hx as [<- | Hx]; [ eexists; left; reflexivity | ].
    destruct (IH [] x Hx) as (kind & Hk). exists kind. right. exact Hk.
  - destruct Hx as [<- | Hx]; [ eexists; left; reflexivity | ].
    destruct (IH ks x Hx) as (kind & Hk). exists kind. right. exact Hk.
Qed.

Lemma mask_kept (is_exn : bool) (params : list variable) (md : handler_metadata)
    (hb : expr) :
  forallb (fun '(_, kind) => value_or_naked kind)
    (with_kinds params (hm_params_kinds md)) = true ->
  forallb (fun keep => keep) (handler_mask sol is_exn (Handler params md hb))
  = true ->
  ∀ p, p ∈ params ->
    s_has_usage sol (Node_variable p) = true
    ∨ (is_exn = true ∧ ∃ rest, params = p :: rest).
Proof.
  intros Hv Hk p Hp. cbn [handler_mask] in Hk. unfold params_to_keep in Hk.
  set (l := with_kinds params (hm_params_kinds md)) in *.
  set (fb := fun x => is_exn && match l with
                                 | (first, _) :: _ => Pos.eqb x first
                                 | [] => false
                                 end).
  destruct (with_kinds_in params (hm_params_kinds md) p Hp) as (kind & Hin).
  destruct (kept_all fb l Hv Hk p kind Hin) as [H | H]; [ left; exact H | ].
  right. unfold fb in H. apply andb_true_iff in H as [He Hf].
  split; [ exact He | ].
  destruct params as [ | q rest]; [ destruct Hp | ].
  unfold l in Hf. destruct (hm_params_kinds md); cbn [with_kinds] in Hf;
    apply Pos.eqb_eq in Hf; subst q; exists rest; reflexivity.
Qed.

Lemma mask_first (is_exn : bool) (q : variable) (rest : list variable)
    (md : handler_metadata) (hb : expr) :
  forallb (fun '(_, kind) => value_or_naked kind)
    (with_kinds (q :: rest) (hm_params_kinds md)) = true ->
  match handler_mask sol is_exn (Handler (q :: rest) md hb) with
  | keep :: _ => keep
  | [] => true
  end = true ->
  s_has_usage sol (Node_variable q) = true ∨ is_exn = true.
Proof.
  intros Hv Hk. cbn [handler_mask] in Hk. unfold params_to_keep in Hk.
  destruct (hm_params_kinds md) as [ | k ks]; cbn [with_kinds map] in Hk, Hv.
  - apply orb_true_iff in Hk as [Hk | Hk];
      [ left; exact Hk | right; apply andb_true_iff in Hk as [Hk _];
                         exact Hk ].
  - cbn [forallb] in Hv. apply andb_true_iff in Hv as [Hv _].
    apply orb_true_iff in Hk as [Hk | Hk];
      [ left | right; apply andb_true_iff in Hk as [Hk _]; exact Hk ].
    unfold is_var_used in Hk. destruct k; cbn in Hv;
      first [ discriminate Hv | exact Hk ].
Qed.

(* The parameters of the continuations in scope. *)
Definition EnvR (env : traverse_env) (masks : finite_map (list bool))
    (L : list fact) : Prop :=
  ∀ k ps, lookup k (FlambdaReaperTraversal.env_conts env) = Some ps ->
    (∃ is_exn params md hb,
       ps = map Node_variable params
       ∧ lookup k masks = Some (handler_mask sol is_exn (Handler params md hb))
       ∧ forallb (fun '(_, kind) => value_or_naked kind)
           (with_kinds params (hm_params_kinds md)) = true
       ∧ (is_exn = true -> ∀ q rest, params = q :: rest ->
            s_has_usage sol (Node_variable q) = true
            ∨ Fact_any_usage (Node_variable q) ∈ L
            ∨ ∃ id, env_current_code_id env = Some id
                    ∧ Fact_use (Node_code_id id) (Node_variable q) ∈ L))
    ∨ (lookup k masks = None
       ∧ ∀ p, p ∈ ps -> p = top_ret ∨ Fact_any_usage p ∈ L
          ∨ ∃ b k', Fact_constructor b (Field_return_of_call k') p ∈ L).

Lemma EnvR_mono (env : traverse_env) (masks : finite_map (list bool))
    (L L' : list fact) :
  incl L L' -> EnvR env masks L -> EnvR env masks L'.
Proof.
  intros Hi H k ps Hk. destruct (H k ps Hk) as
    [(is_exn & params & md & hb & E1 & E2 & E3 & E4) | (E1 & E2)].
  - left. exists is_exn, params, md, hb.
    split; [ exact E1 | split; [ exact E2 | split; [ exact E3 | ] ] ].
    intros He q rest Eq. destruct (E4 He q rest Eq)
      as [H1 | [H1 | (id & H2 & H3)]];
      [ left; exact H1 | right; left; exact (Hi _ H1) | right; right ].
    exists id. exact (conj H2 (Hi _ H3)).
  - right. split; [ exact E1 | ].
    intros p Hp. destruct (E2 p Hp) as [H1 | [H1 | (b & k' & H1)]];
      [ left; exact H1 | right; left; exact (Hi _ H1) | right; right ].
    exists b, k'. exact (Hi _ H1).
Qed.

Lemma EnvR_ret (env : traverse_env) (masks : finite_map (list bool))
    (L : list fact) (ap : apply_expr) :
  EnvR env masks L -> call_conts_kept masks ap = true ->
  ∀ ps, lookup (ap_continuation ap) (FlambdaReaperTraversal.env_conts env)
        = Some ps ->
  ∀ p, p ∈ ps -> RApre L env p.
Proof.
  intros H Hc ps Hk p Hp. unfold call_conts_kept in Hc.
  apply andb_true_iff in Hc as [Hc _].
  destruct (H _ ps Hk) as
    [(is_exn & params & md & hb & -> & E2 & E3 & E4) | (E1 & E2)].
  - rewrite E2 in Hc. apply in_map_iff in Hp as (q & <- & Hq).
    destruct (mask_kept is_exn params md hb E3 Hc q Hq)
      as [Hu | (He & rest & Eq)]; [ left; exact Hu | ].
    destruct (E4 He q rest Eq) as [H1 | [H1 | (id & H2 & H3)]];
      [ left; exact H1 | right; right; left; exact H1 | ].
    right; right; right; right. exists id. exact (conj H3 H2).
  - destruct (E2 p Hp) as [H1 | [H1 | H1]];
      [ right; left; exact H1 | right; right; left; exact H1
      | right; right; right; left; exact H1 ].
Qed.

Lemma EnvR_exn (env : traverse_env) (masks : finite_map (list bool))
    (L : list fact) (ap : apply_expr) :
  EnvR env masks L -> call_conts_kept masks ap = true ->
  ∀ p rest,
    lookup (ap_exn_continuation ap) (FlambdaReaperTraversal.env_conts env)
    = Some (p :: rest) ->
  RApre L env p.
Proof.
  intros H Hc p rest Hk. unfold call_conts_kept in Hc.
  apply andb_true_iff in Hc as [_ Hc].
  destruct (H _ _ Hk) as
    [(is_exn & params & md & hb & E1 & E2 & E3 & E4) | (E1 & E2)].
  - rewrite E2 in Hc. destruct params as [ | q rest']; [ discriminate E1 | ].
    cbn [map] in E1. injection E1 as -> _.
    destruct (mask_first is_exn q rest' md hb E3 Hc) as [Hu | He];
      [ left; exact Hu | ].
    destruct (E4 He q rest' eq_refl) as [H1 | [H1 | (id & H2 & H3)]];
      [ left; exact H1 | right; right; left; exact H1 | ].
    right; right; right; right. exists id. exact (conj H3 H2).
  - destruct (E2 p (or_introl eq_refl)) as [H1 | [H1 | H1]];
      [ right; left; exact H1 | right; right; left; exact H1
      | right; right; right; left; exact H1 ].
Qed.

(* ======================================================================== *)
(* The calls                                                                *)
(* ======================================================================== *)

Lemma cur_made (Cn : node -> code_id -> Prop) (env : traverse_env)
    (lo hi : positive) :
  (∀ x id, Cn x id -> ∃ m, x = Node_made m) ->
  ∀ x id, cur_set env lo hi Cn x id -> ∃ m, x = Node_made m.
Proof.
  intros H x id [Hc | (_ & m & -> & _)]; [ exact (H x id Hc) | exists m;
                                           reflexivity ].
Qed.

(* The read of the callee and the delayed facts of a call, with the sets
   fixed. *)
Lemma call_read (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (HCm : ∀ x id, Cn x id -> ∃ m, x = Node_made m)
    (HUm : ∀ x, Un x -> ∃ m, x = Node_made m)
    (ap : apply_expr) (e : closure_entry_point) (cw : node) (c : acc) :
  all_good Cn Un c -> okn Cn Un c cw ->
  all_good Cn Un
    (add_fact (Fact_accessor cw (Field_call_witness e)
                 (node_of_simple (ap_callee ap))) c).
Proof.
  intros G N.
  assert (Ncl : okn Cn Un c (node_of_simple (ap_callee ap)))
    by exact (okn_simple Cn Un HCm HUm c (ap_callee ap)).
  apply ag_add; [ exact G | ]. intros g [<- | []].
  destruct (fgood_of_okn Cn Un c
              (Fact_accessor cw (Field_call_witness e)
                 (node_of_simple (ap_callee ap))))
    as (K1 & K2 & K3).
  - intros y Hy. destruct Hy as [<- | [<- | []]]; assumption.
  - exact I.
  - exact (conj K1 (conj (K2 _) K3)).
Qed.

Lemma call_apply (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (HCm : ∀ x id, Cn x id -> ∃ m, x = Node_made m)
    (HUm : ∀ x, Un x -> ∃ m, x = Node_made m)
    (env : traverse_env) (ap : apply_expr) (id : code_id) (cw : node)
    (b : bool) (c : acc) :
  all_good Cn Un c -> okn Cn Un c cw ->
  all_good Cn Un (add_apply env id (node_of_simple (ap_callee ap)) cw b c).
Proof.
  intros G N.
  exact (proj1 (ag_add_apply Cn Un env id _ cw b c
                  (okn_simple Cn Un HCm HUm c (ap_callee ap)) N G)).
Qed.

Lemma call_kind_step (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (HCm : ∀ x id, Cn x id -> ∃ m, x = Node_made m)
    (HUm : ∀ x, Un x -> ∃ m, x = Node_made m)
    (env : traverse_env) (ap : apply_expr) (ex : node) (rs : list node)
    (a : acc) :
  all_good Cn Un a ->
  (∀ r, r ∈ rs ->
     ~ cnode Cn r ∧ made_lt r (acc_next a) ∧ RApre (acc_facts a) env r) ->
  ~ cnode Cn ex -> made_lt ex (acc_next a) ->
  RApre (acc_facts a) env ex ∨ Un ex ->
  ∃ Cn', (∀ x id, Cn' x id -> ∃ m, x = Node_made m)
    ∧ all_good Cn' Un (traverse_call_kind env ap ex rs a)
    ∧ sub_sets Cn Cn' Un Un (acc_next a).
Proof.
  intros H Hrs Hx1 Hx2 Hx3. unfold traverse_call_kind.
  set (b := note_simple (ap_callee ap) a).
  assert (Hb : all_good Cn Un b) by (apply ag_note; exact H).
  assert (Eb1 : acc_next b = acc_next a)
    by (unfold b; destruct (ap_callee ap); reflexivity).
  assert (Eb2 : acc_facts b = acc_facts a)
    by (unfold b; destruct (ap_callee ap); reflexivity).
  rewrite <- Eb1, <- Eb2 in Hrs. rewrite <- Eb1 in Hx2.
  rewrite <- Eb2 in Hx3. rewrite <- Eb1.
  destruct (ap_call_kind ap) as [id | | o].
  - destruct (known_step Cn Un env ap rs ex b Hb Hrs Hx1 Hx2 Hx3)
      as (G & N & S & _ & _).
    destruct (make_known_arity_apply_widget env ap rs ex b) as [cw c] eqn:E.
    cbn [fst snd] in G, N, S.
    set (Cn' := cur_set env (acc_next b) (Pos.succ (acc_next b)) Cn) in *.
    assert (HCm' : ∀ x id, Cn' x id -> ∃ m, x = Node_made m)
      by (apply cur_made; exact HCm).
    pose proof (call_read Cn' Un HCm' HUm ap Known_arity_code_pointer cw c G N)
      as G1.
    assert (N1 : okn Cn' Un (add_fact (Fact_accessor cw
                   (Field_call_witness Known_arity_code_pointer)
                   (node_of_simple (ap_callee ap))) c) cw)
      by (apply (okn_mono Cn' Un c); [ cbn; lia | exact N ]).
    exists Cn'. split; [ exact HCm' | split; [ | exact S ] ].
    destruct (env_should_preserve_direct_calls env);
      [ apply call_apply; assumption | | apply call_apply; assumption ].
    destruct (negb _); [ apply call_apply; assumption | exact G1 ].
  - destruct (unknown_step Cn Un env ap rs ex b Hb Hrs Hx1 Hx2 Hx3)
      as (hi & G & N & S & _ & _).
    destruct (make_unknown_arity_apply_widget env ap rs ex b) as [cw c]
      eqn:E. cbn [fst snd] in G, N, S.
    set (Cn' := cur_set env (Pos.succ (acc_next b)) hi Cn) in *.
    assert (HCm' : ∀ x id, Cn' x id -> ∃ m, x = Node_made m)
      by (apply cur_made; exact HCm).
    exists Cn'. split; [ exact HCm' | split; [ | exact S ] ].
    exact (call_read Cn' Un HCm' HUm ap Unknown_arity_code_pointer cw c G N).
  - destruct (known_step Cn Un env ap rs ex b Hb Hrs Hx1 Hx2 Hx3)
      as (G & N & S & _ & _).
    destruct (make_known_arity_apply_widget env ap rs ex b) as [cw c] eqn:E.
    cbn [fst snd] in G, N, S.
    set (Cn' := cur_set env (acc_next b) (Pos.succ (acc_next b)) Cn) in *.
    assert (HCm' : ∀ x id, Cn' x id -> ∃ m, x = Node_made m)
      by (apply cur_made; exact HCm).
    exists Cn'. split; [ exact HCm' | split; [ | exact S ] ].
    exact (call_read Cn' Un HCm' HUm ap Known_arity_code_pointer cw c G N).
Qed.

Definition env_okn (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (env : traverse_env) (a : acc) : Prop :=
  ∀ k ps p, (k, ps) ∈ FlambdaReaperTraversal.env_conts env -> p ∈ ps ->
    okn Cn Un a p.

Lemma sub_sets_trans (C1 C2 C3 : node -> code_id -> Prop)
    (U1 U2 U3 : node -> Prop) (p q : positive) :
  sub_sets C1 C2 U1 U2 p -> sub_sets C2 C3 U2 U3 q -> (p <= q)%positive ->
  sub_sets C1 C3 U1 U3 p.
Proof.
  intros (A1 & A2 & A3 & A4) (B1 & B2 & B3 & B4) Hle.
  split; [ intros x id H; exact (B1 _ _ (A1 _ _ H)) | ].
  split; [ intros x H; exact (B2 _ (A2 _ H)) | ].
  split.
  - intros x id H. destruct (B3 x id H) as [H' | (m & -> & Hm)];
      [ exact (A3 _ _ H') | right; exists m; split; [ reflexivity | lia ] ].
  - intros x H. destruct (B4 x H) as [H' | (m & -> & Hm)];
      [ exact (A4 _ H') | right; exists m; split; [ reflexivity | lia ] ].
Qed.

Lemma sub_sets_refl (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (p : positive) : sub_sets Cn Cn Un Un p.
Proof.
  split; [ auto | split; [ auto | split; intros; left; assumption ] ].
Qed.

Lemma find_cont_found (env : traverse_env) (k : continuation) (n : nat)
    (a : acc) (ps : list node) :
  lookup k (FlambdaReaperTraversal.env_conts env) = Some ps ->
  find_cont env k n a = (ps, a).
Proof. intros L. unfold find_cont. rewrite L. reflexivity. Qed.

Lemma traverse_apply_step (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (HCm : ∀ x id, Cn x id -> ∃ m, x = Node_made m)
    (HUm : ∀ x, Un x -> ∃ m, x = Node_made m)
    (env : traverse_env) (masks : finite_map (list bool)) (ap : apply_expr)
    (a : acc) :
  all_good Cn Un a -> env_okn Cn Un env a ->
  EnvR env masks (acc_facts a) -> call_conts_kept masks ap = true ->
  ∃ Cn' Un', (∀ x id, Cn' x id -> ∃ m, x = Node_made m)
    ∧ (∀ x, Un' x -> ∃ m, x = Node_made m)
    ∧ all_good Cn' Un' (traverse_apply env ap a)
    ∧ sub_sets Cn Cn' Un Un' (acc_next a).
Proof.
  intros H Henv HR Hc. unfold traverse_apply.
  set (n1 := length (unarize (ap_return_arity ap))).
  set (n2 := Datatypes.S (length (ap_exn_extra_args ap))).
  destruct (ag_find_cont Cn Un env (ap_continuation ap) n1 a H)
    as (Gb & Lb & Ib & Nb).
  (* the return arguments *)
  assert (Hrs : ∀ r, r ∈ fst (find_cont env (ap_continuation ap) n1 a) ->
            ~ cnode Cn r
            ∧ made_lt r (acc_next (snd (find_cont env (ap_continuation ap) n1
              a)))
            ∧ RApre (acc_facts (snd (find_cont env (ap_continuation ap) n1 a)))
                env r).
  { intros r Hr.
    destruct (lookup (ap_continuation ap) (FlambdaReaperTraversal.env_conts
      env))
      as [ps | ] eqn:L.
    - rewrite (find_cont_found env _ n1 a ps L) in Hr |- *. cbn [fst snd] in *.
      destruct (Henv _ ps r (lookup_in _ _ _ L) Hr) as (K1 & _ & K3).
      exact (conj K1 (conj K3 (EnvR_ret env masks _ ap HR Hc ps L r Hr))).
    - destruct (Nb eq_refl r Hr) as ((K1 & _ & K3) & K4).
      split; [ exact K1 | split; [ exact K3 | right; right; left; exact K4 ] ].
        }
  destruct (find_cont env (ap_continuation ap) n1 a) as [rs b] eqn:K1.
  cbn [fst snd] in Gb, Lb, Ib, Nb, Hrs.
  assert (Henvb : env_okn Cn Un env b)
    by (intros k ps p Hk Hp; exact (okn_mono _ _ _ _ _ Lb (Henv k ps p Hk Hp))).
  assert (HRb : EnvR env masks (acc_facts b)) by exact (EnvR_mono _ _ _ _ Ib
    HR).
  destruct (ag_find_cont Cn Un env (ap_exn_continuation ap) n2 b Gb)
    as (Gc & Lc & Ic & Nc).
  assert (Hex : ∀ p rest, fst (find_cont env (ap_exn_continuation ap) n2 b)
                          = p :: rest ->
            okn Cn Un (snd (find_cont env (ap_exn_continuation ap) n2 b)) p
            ∧ RApre (acc_facts (snd (find_cont env (ap_exn_continuation ap) n2
              b)))
                env p).
  { intros p rest Ep.
    destruct (lookup (ap_exn_continuation ap)
                (FlambdaReaperTraversal.env_conts env)) as [ps | ] eqn:L.
    - rewrite (find_cont_found env _ n2 b ps L) in Ep |- *. cbn [fst snd] in *.
      subst ps.
      split; [ exact (Henvb _ _ p (lookup_in _ _ _ L) (or_introl eq_refl)) | ].
      exact (EnvR_exn env masks _ ap HRb Hc p rest L).
    - assert (Hp : p ∈ fst (find_cont env (ap_exn_continuation ap) n2 b))
        by (rewrite Ep; left; reflexivity).
      destruct (Nc eq_refl p Hp) as [K1' K2'].
      split; [ exact K1' | right; right; left; exact K2' ]. }
  assert (Hokc : ∀ p, p ∈ fst (find_cont env (ap_exn_continuation ap) n2 b) ->
            okn Cn Un (snd (find_cont env (ap_exn_continuation ap) n2 b)) p).
  { intros p Hp.
    destruct (lookup (ap_exn_continuation ap)
                (FlambdaReaperTraversal.env_conts env)) as [ps | ] eqn:L.
    - rewrite (find_cont_found env _ n2 b ps L) in Hp |- *. cbn [fst snd] in *.
      exact (Henvb _ _ p (lookup_in _ _ _ L) Hp).
    - exact (proj1 (Nc eq_refl p Hp)). }
  destruct (find_cont env (ap_exn_continuation ap) n2 b) as [eps c] eqn:K2.
  cbn [fst snd] in Gc, Lc, Ic, Nc, Hex, Hokc.
  assert (Hrsc : ∀ r, r ∈ rs ->
            ~ cnode Cn r ∧ made_lt r (acc_next c) ∧ RApre (acc_facts c) env r).
  { intros r Hr. destruct (Hrs r Hr) as (K1' & K2' & K3').
    split; [ exact K1' | split; [ exact (made_lt_mono _ _ _ K2' Lc)
                                | exact (RApre_mono _ _ _ _ Ic K3') ] ]. }
  destruct eps as [ | p extra].
  - (* a fresh exception node, of [Un] *)
    set (x := Node_made (acc_next c)).
    set (Un' := fun y => Un y ∨ y = x).
    assert (HUm' : ∀ y, Un' y -> ∃ m, y = Node_made m)
      by (intros y [Hy | ->]; [ exact (HUm y Hy) | exists (acc_next c);
                                reflexivity ]).
    assert (HS : sub_sets Cn Cn Un Un' (acc_next c)).
    { split; [ auto | split; [ intros y Hy; left; exact Hy | split ] ].
      - intros y id Hy. left. exact Hy.
      - intros y [Hy | ->]; [ left; exact Hy | right ].
        exists (acc_next c). split; [ reflexivity | lia ]. }
    assert (Gd : all_good Cn Un' (snd (fresh c))).
    { apply (all_good_grow Cn Cn Un Un' c); try reflexivity;
        [ exact Gc | exact HS | cbn; lia | | ].
      - intros y id Hy. destruct Gc as (_ & _ & _ & _ & HC & _).
        destruct (HC y id Hy) as (m & -> & Hm). exists m.
        split; [ reflexivity | cbn; lia ].
      - intros y [Hy | ->].
        + destruct Gc as (_ & _ & _ & _ & _ & HU).
          destruct (HU y Hy) as (m & -> & Hm). exists m.
          split; [ reflexivity | cbn; lia ].
        + exists (acc_next c). split; [ reflexivity | cbn; lia ]. }
    destruct (sets_below Cn Un c (acc_next c) Gc (Pos.le_refl _)) as [Nx _].
    destruct (call_kind_step Cn Un' HCm HUm' env ap x rs (snd (fresh c)) Gd)
      as (Cn' & HCm' & G' & S'); cbn [fresh snd acc_next acc_facts].
    + intros r Hr. destruct (Hrsc r Hr) as (K1' & K2' & K3').
      split; [ exact K1' | split; [ eapply made_lt_mono; [ exact K2' | lia ]
                                  | exact K3' ] ].
    + intros (id & Hc'). exact (Nx id Hc').
    + apply ml_made. lia.
    + right. right. reflexivity.
    + exists Cn', Un'. split; [ exact HCm' | split; [ exact HUm' | ] ].
      split; [ exact G' | ].
      apply (sub_sets_trans Cn Cn Cn' Un Un' Un' _ (acc_next (snd (fresh c))));
        [ | exact S' | cbn; lia ].
      apply (sub_sets_trans Cn Cn Cn Un Un Un' _ (acc_next c));
        [ apply sub_sets_refl | exact HS | lia ].
  - destruct (Hex p extra eq_refl) as (Np & Rp).
    set (d := add_facts _ (note_simples (exn_extra_simples ap) c)).
    assert (Gd : all_good Cn Un d).
    { pose proof (ag_notes Cn Un (exn_extra_simples ap) c Gc) as G'.
      destruct (note_simples_eq (exn_extra_simples ap) c)
        as (E1 & E2 & _ & _ & _).
      apply ag_add; [ exact G' | ].
      intros g Hg. apply in_map_iff in Hg as ([q s] & <- & Hin).
      assert (Nq : okn Cn Un (note_simples (exn_extra_simples ap) c) q).
      { apply (okn_mono Cn Un c); [ rewrite E2; lia | ].
        exact (Hokc q (or_intror (in_combine_l _ _ _ _ Hin))). }
      destruct (fgood_of_okn Cn Un (note_simples (exn_extra_simples ap) c)
                  (Fact_alias q (node_of_simple s))) as (K1' & K2' & K3').
      + intros y Hy. destruct Hy as [<- | [<- | []]];
          [ exact Nq | exact (okn_simple Cn Un HCm HUm _ s) ].
      + exact I.
      + exact (conj K1' (conj (K2' _) K3')). }
    destruct (note_simples_eq (exn_extra_simples ap) c)
      as (E1 & E2 & _ & _ & _).
    assert (Ed1 : acc_next d = acc_next c) by (unfold d; cbn; exact E2).
    assert (Ed2 : incl (acc_facts c) (acc_facts d)).
    { unfold d. cbn [add_facts acc_facts]. rewrite E1. intros y Hy.
      apply in_or_app. right. exact Hy. }
    destruct Np as (Np1 & Np2 & Np3).
    destruct (call_kind_step Cn Un HCm HUm env ap p rs d Gd)
      as (Cn' & HCm' & G' & S').
    + intros r Hr. destruct (Hrsc r Hr) as (K1' & K2' & K3').
      split; [ exact K1' | split; [ rewrite Ed1; exact K2'
                                  | exact (RApre_mono _ _ _ _ Ed2 K3') ] ].
    + exact Np1.
    + rewrite Ed1. exact Np3.
    + left. exact (RApre_mono _ _ _ _ Ed2 Rp).
    + exists Cn', Un. split; [ exact HCm' | split; [ exact HUm | ] ].
      split; [ exact G' | ].
      apply (sub_sets_trans Cn Cn Cn' Un Un Un _ (acc_next d));
        [ apply sub_sets_refl | exact S' | lia ].
Qed.

(* ======================================================================== *)
(* The traversal of a term                                                  *)
(* ======================================================================== *)

Lemma transfer (Cn Cn' : node -> code_id -> Prop) (Un Un' : node -> Prop)
    (env : traverse_env) (masks : finite_map (list bool)) (a a' : acc) :
  sub_sets Cn Cn' Un Un' (acc_next a) -> W4S.grows a a' ->
  env_okn Cn Un env a -> EnvR env masks (acc_facts a) ->
  env_okn Cn' Un' env a' ∧ EnvR env masks (acc_facts a').
Proof.
  intros HS (Gi & _ & _ & _ & _ & Gn) He HR. split.
  - intros k ps p Hk Hp. exact (okn_grow _ _ _ _ _ _ _ HS Gn (He k ps p Hk Hp)).
  - exact (EnvR_mono _ _ _ _ Gi HR).
Qed.

Lemma in_add_rec_conts (env : traverse_env)
    (hs : list (continuation * continuation_handler)) (k : continuation)
    (ps : list node) :
  (k, ps) ∈ FlambdaReaperTraversal.env_conts (add_rec_conts env hs) ->
  (∃ h, (k, h) ∈ hs ∧ ps = handler_params h)
  ∨ (k, ps) ∈ FlambdaReaperTraversal.env_conts env.
Proof.
  induction hs as [ | [k0 h0] hs IH]; intros Hin; [ right; exact Hin | ].
  cbn [add_rec_conts fold_right add_cont FlambdaReaperTraversal.env_conts]
    in Hin.
  destruct Hin as [E | Hin].
  - injection E as <- <-. left. exists h0. split; [ left; reflexivity
                                                 | reflexivity ].
  - destruct (IH Hin) as [(h & Hh & E) | H]; [ left | right; exact H ].
    exists h. split; [ right; exact Hh | exact E ].
Qed.

Lemma lookup_rec (env : traverse_env) (masks : finite_map (list bool))
    (hs : list (continuation * continuation_handler)) (k : continuation)
    (ps : list node) :
  lookup k (FlambdaReaperTraversal.env_conts (add_rec_conts env hs))
  = Some ps ->
  (∃ h, ps = handler_params h
        ∧ lookup k (map (fun '(k, h) => (k, handler_mask sol false h)) hs
                    ++ masks)
          = Some (handler_mask sol false h)
        ∧ (k, h) ∈ hs)
  ∨ (lookup k (FlambdaReaperTraversal.env_conts env) = Some ps
     ∧ lookup k (map (fun '(k, h) => (k, handler_mask sol false h)) hs
                 ++ masks)
       = lookup k masks).
Proof.
  induction hs as [ | [k0 h0] hs IH]; intros L;
    [ right; split; [ exact L | reflexivity ] | ].
  cbn [add_rec_conts fold_right add_cont FlambdaReaperTraversal.env_conts]
    in L.
  cbn [map app]. rewrite lookup_cons in L. rewrite !lookup_cons.
  destruct (Pos.eqb k k0) eqn:E.
  - injection L as <-. left. exists h0. apply Pos.eqb_eq in E. subst k0.
    split; [ reflexivity | split; [ reflexivity | left; reflexivity ] ].
  - destruct (IH L) as [(h & Eps & Em & Hin) | (L' & Em)].
    + left. exists h. split; [ exact Eps | split; [ exact Em | ] ].
      right. exact Hin.
    + right. split; [ exact L' | exact Em ].
Qed.

Lemma exn_first (env : traverse_env) (q : variable) (rest : list variable)
    (md : handler_metadata) (hb : expr) (a : acc) :
  hm_is_exn_handler md = true ->
  Fact_any_usage (Node_variable q)
    ∈ acc_facts (exn_handler_deps env (Handler (q :: rest) md hb) a)
  ∨ ∃ id, env_current_code_id env = Some id
          ∧ Fact_use (Node_code_id id) (Node_variable q)
            ∈ acc_facts (exn_handler_deps env (Handler (q :: rest) md hb) a).
Proof.
  intros He. unfold exn_handler_deps. rewrite He. unfold cond_any_usage.
  destruct (env_current_code_id env) as [id | ]; cbn.
  - right. exists id. split; [ reflexivity | left; reflexivity ].
  - left. left. reflexivity.
Qed.

Section Term.

Variable F0 : facts.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variables ids prepared : list code_id.

Definition tgoal (env : traverse_env) (masks : finite_map (list bool))
    (a a' : acc) : Prop :=
  ∀ Cn Un,
    (∀ x id, Cn x id -> ∃ m, x = Node_made m) ->
    (∀ x, Un x -> ∃ m, x = Node_made m) ->
    all_good Cn Un a -> env_okn Cn Un env a -> EnvR env masks (acc_facts a) ->
    ∃ Cn' Un', (∀ x id, Cn' x id -> ∃ m, x = Node_made m)
      ∧ (∀ x, Un' x -> ∃ m, x = Node_made m)
      ∧ all_good Cn' Un' a' ∧ sub_sets Cn Cn' Un Un' (acc_next a).

Lemma tgoal_fixed (env : traverse_env) (masks : finite_map (list bool))
    (a a' : acc) :
  (∀ Cn Un, (∀ x id, Cn x id -> ∃ m, x = Node_made m) ->
     (∀ x, Un x -> ∃ m, x = Node_made m) ->
     all_good Cn Un a -> env_okn Cn Un env a -> all_good Cn Un a') ->
  tgoal env masks a a'.
Proof.
  intros H Cn Un HCm HUm G He HR. exists Cn, Un.
  split; [ exact HCm | split; [ exact HUm | split ] ].
  - exact (H Cn Un HCm HUm G He).
  - apply sub_sets_refl.
Qed.

Lemma tgoal_trans (env : traverse_env) (masks : finite_map (list bool))
    (a a1 a2 : acc) :
  W4S.grows a a1 -> tgoal env masks a a1 -> tgoal env masks a1 a2 ->
  tgoal env masks a a2.
Proof.
  intros Gr H1 H2 Cn Un HCm HUm G He HR.
  destruct (H1 Cn Un HCm HUm G He HR) as (Cn1 & Un1 & HCm1 & HUm1 & G1 & S1).
  destruct (transfer _ _ _ _ env masks a a1 S1 Gr He HR) as [He1 HR1].
  destruct (H2 Cn1 Un1 HCm1 HUm1 G1 He1 HR1)
    as (Cn2 & Un2 & HCm2 & HUm2 & G2 & S2).
  exists Cn2, Un2. split; [ exact HCm2 | split; [ exact HUm2 | ] ].
  split; [ exact G2 | ].
  destruct Gr as (_ & _ & _ & _ & _ & Gn).
  exact (sub_sets_trans _ _ _ _ _ _ _ _ S1 S2 Gn).
Qed.

Lemma reads_traverse :
  (∀ e, plain_expr e = true -> valued_params e = true ->
     ∀ masks env a,
     plain_rebuild_expr F0 sol pdc pres ids prepared masks e = true ->
     tgoal env masks a (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> valued_handler h = true ->
       ∀ masks env a,
       plain_rebuild_handler F0 sol pdc pres ids prepared masks h = true ->
       tgoal env masks a (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> valued_params e = true ->
              ∀ masks env a,
              plain_rebuild_expr F0 sol pdc pres ids prepared masks e = true ->
              tgoal env masks a (traverse env e a))
           (fun h => plain_handler h = true -> valued_handler h = true ->
              ∀ masks env a,
              plain_rebuild_handler F0 sol pdc pres ids prepared masks h
              = true ->
              tgoal env masks a (traverse_handler env h a))).
  - intros x kind d body IH Hp Hv masks env a Hr.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [_ Hb].
    cbn [valued_params] in Hv.
    cbn [plain_rebuild_expr] in Hr. apply andb_true_iff in Hr as [_ Hr].
    cbn [traverse].
    apply (tgoal_trans _ _ _ (traverse_named env x d a));
      [ apply W4S.grows_traverse_named | | exact (IH Hb Hv masks env _ Hr) ].
    apply tgoal_fixed. intros Cn Un HCm HUm G _.
    exact (ag_traverse_named Cn Un HCm HUm env x d a G).
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp Hv masks env a Hr.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [valued_params] in Hv. apply andb_true_iff in Hv as [Hvh Hvb].
    cbn [plain_rebuild_expr] in Hr. apply andb_true_iff in Hr as [Hrh Hrb].
    cbn [traverse].
    set (b := traverse_handler env h a).
    set (c := exn_handler_deps env h b).
    apply (tgoal_trans _ _ _ b);
      [ apply (proj2 W4S.grows_traverse); exact Hh
      | exact (IHh Hh Hvh masks env a Hrh) | ].
    intros Cn Un HCm HUm G He HR.
    assert (Gc : all_good Cn Un c)
      by exact (ag_exn_handler Cn Un HCm HUm env h b G).
    pose proof (W4S.grows_exn_handler env h b) as Gr.
    destruct (transfer Cn Cn Un Un env masks b c (sub_sets_refl _ _ _) Gr He HR)
      as [Hec HRc].
    assert (He' : env_okn Cn Un (add_cont env k (handler_params h)) c).
    { intros k' ps p Hk Hp'. cbn [add_cont FlambdaReaperTraversal.env_conts]
        in Hk.
      destruct Hk as [E | Hk]; [ | exact (Hec k' ps p Hk Hp') ].
      injection E as <- <-. destruct h as [params md hb].
      cbn [handler_params] in Hp'. apply in_map_iff in Hp' as (q & <- & _).
      apply (okn_nm Cn Un HCm HUm). intros m; discriminate. }
    assert (HR' : EnvR (add_cont env k (handler_params h))
                    ((k, handler_mask sol (handler_is_exn_handler h) h)
                     :: masks) (acc_facts c)).
    { intros k' ps L. cbn [add_cont FlambdaReaperTraversal.env_conts] in L.
      cbn [add_cont env_current_code_id].
      rewrite lookup_cons in L. rewrite !lookup_cons. destruct (Pos.eqb k' k).
      - injection L as <-. left. destruct h as [params md hb].
        exists (hm_is_exn_handler md), params, md, hb.
        split; [ reflexivity | split; [ reflexivity | ] ].
        cbn [valued_handler] in Hvh. apply andb_true_iff in Hvh as [Hk _].
        split; [ exact Hk | ].
        intros He1 q rest Eq. subst params.
        destruct (exn_first env q rest md hb b He1) as [H1 | (id & H2 & H3)].
        + right; left. exact H1.
        + right; right. exists id. split; [ exact H2 | exact H3 ].
      - destruct (HRc k' ps L) as
          [(is_exn & params & md & hb & E1 & E2 & E3 & E4) | (E1 & E2)].
        + left. exists is_exn, params, md, hb.
          split; [ exact E1 | split; [ exact E2 | split; [ exact E3 | ] ] ].
          exact E4.
        + right. split; [ exact E1 | exact E2 ]. }
    destruct (IH Hb Hvb _ (add_cont env k (handler_params h)) c Hrb Cn Un
                HCm HUm Gc He' HR')
      as (Cn' & Un' & HCm' & HUm' & G' & S').
    exists Cn', Un'. split; [ exact HCm' | split; [ exact HUm' | ] ].
    split; [ exact G' | ].
    destruct Gr as (_ & _ & _ & _ & _ & Gn).
    exact (sub_sets_trans _ _ _ _ _ _ _ _ (sub_sets_refl _ _ _) S' Gn).
  - intros handlers body IHh IH Hp Hv masks env a Hr.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [valued_params] in Hv. apply andb_true_iff in Hv as [Hvhs Hvb].
    cbn [plain_rebuild_expr] in Hr. apply andb_true_iff in Hr as [Hrhs Hrb].
    rewrite forallb_forall in Hhs, Hvhs, Hrhs.
    cbn [traverse].
    set (env' := add_rec_conts env handlers).
    set (masks' := map (fun '(k, h) => (k, handler_mask sol false h)) handlers
                   ++ masks).
    destruct (FlambdaReaperFlowProofs.add_rec_conts_fields env handlers)
      as (Ecur & _).
    intros Cn Un HCm HUm G He HR.
    assert (He' : ∀ Cn Un a, env_okn Cn Un env a ->
              (∀ x id, Cn x id -> ∃ m, x = Node_made m) ->
              (∀ x, Un x -> ∃ m, x = Node_made m) ->
              env_okn Cn Un env' a).
    { intros Cn0 Un0 a0 He0 HC0 HU0 k' ps p Hk Hp'.
      destruct (in_add_rec_conts env handlers k' ps Hk) as [(h & _ & ->) | Hk'];
        [ | exact (He0 k' ps p Hk' Hp') ].
      destruct h as [params md hb]. cbn [handler_params] in Hp'.
      apply in_map_iff in Hp' as (q & <- & _).
      apply (okn_nm Cn0 Un0 HC0 HU0). intros m; discriminate. }
    assert (HR' : ∀ L, EnvR env masks L -> EnvR env' masks' L).
    { intros L0 HR0 k' ps L. destruct (lookup_rec env masks handlers k' ps L)
        as [(h & -> & Em & Hin) | (L' & Em)].
      - left. destruct h as [params md hb].
        exists false, params, md, hb. split; [ reflexivity | ].
        split; [ exact Em | split; [ | intros E; discriminate E ] ].
        specialize (Hvhs _ Hin). cbv beta iota in Hvhs.
        cbn [valued_handler] in Hvhs. apply andb_true_iff in Hvhs as [Hk _].
        exact Hk.
      - unfold masks'. rewrite Em.
        destruct (HR0 k' ps L') as
          [(is_exn & params & md & hb & E1 & E2 & E3 & E4) | (E1 & E2)].
        + left. exists is_exn, params, md, hb.
          split; [ exact E1 | split; [ exact E2 | split; [ exact E3 | ] ] ].
          intros He1 q rest Eq. unfold env'. rewrite Ecur. exact (E4 He1 q rest
            Eq).
        + right. split; [ exact E1 | exact E2 ]. }
    (* the handlers *)
    assert (Hfold : ∀ (l : list (continuation * continuation_handler)) a0 Cn0
      Un0,
              incl l handlers ->
              (∀ x id, Cn0 x id -> ∃ m, x = Node_made m) ->
              (∀ x, Un0 x -> ∃ m, x = Node_made m) ->
              all_good Cn0 Un0 a0 -> env_okn Cn0 Un0 env a0 ->
              EnvR env masks (acc_facts a0) ->
              ∃ Cn1 Un1, (∀ x id, Cn1 x id -> ∃ m, x = Node_made m)
                ∧ (∀ x, Un1 x -> ∃ m, x = Node_made m)
                ∧ all_good Cn1 Un1
                    (List.fold_left (fun a '(_, h) => traverse_handler env' h a)
                       l a0)
                ∧ sub_sets Cn0 Cn1 Un0 Un1 (acc_next a0)
                ∧ env_okn Cn1 Un1 env
                    (List.fold_left (fun a '(_, h) => traverse_handler env' h a)
                       l a0)
                ∧ EnvR env masks
                    (acc_facts (List.fold_left
                                  (fun a '(_, h) => traverse_handler env' h a)
                                  l a0))).
    { induction l as [ | [k h] l IHl]; intros a0 Cn0 Un0 Hl HC0 HU0 G0 He0 HR0.
      - exists Cn0, Un0.
        split; [ exact HC0 | split; [ exact HU0 | split; [ exact G0 | ] ] ].
        split; [ apply sub_sets_refl | split; [ exact He0 | exact HR0 ] ].
      - cbn [List.fold_left].
        assert (Hin : (k, h) ∈ handlers) by (apply Hl; left; reflexivity).
        pose proof (Hhs _ Hin) as Hh1. pose proof (Hvhs _ Hin) as Hvh1.
        pose proof (Hrhs _ Hin) as Hrh1. cbv beta iota in Hh1, Hvh1, Hrh1.
        destruct (IHh k h Hin Hh1 Hvh1 masks' env' a0 Hrh1 Cn0 Un0 HC0 HU0 G0
                    (He' Cn0 Un0 a0 He0 HC0 HU0) (HR' _ HR0))
          as (Cn1 & Un1 & HC1 & HU1 & G1 & S1).
        pose proof (proj2 W4S.grows_traverse h Hh1 env' a0) as Gr.
        destruct (transfer _ _ _ _ env masks a0 _ S1 Gr He0 HR0) as [He1 HR1].
        destruct (IHl _ Cn1 Un1 (fun y Hy => Hl y (or_intror Hy)) HC1 HU1 G1
                    He1 HR1)
          as (Cn2 & Un2 & HC2 & HU2 & G2 & S2 & He2 & HR2).
        exists Cn2, Un2. split; [ exact HC2 | split; [ exact HU2 | ] ].
        split; [ exact G2 | split; [ | split; [ exact He2 | exact HR2 ] ] ].
        destruct Gr as (_ & _ & _ & _ & _ & Gn).
        exact (sub_sets_trans _ _ _ _ _ _ _ _ S1 S2 Gn). }
    destruct (Hfold handlers a Cn Un (fun y Hy => Hy) HCm HUm G He HR)
      as (Cn1 & Un1 & HC1 & HU1 & G1 & S1 & He1 & HR1).
    destruct (IH Hb Hvb masks' env' _ Hrb Cn1 Un1 HC1 HU1 G1
                (He' Cn1 Un1 _ He1 HC1 HU1) (HR' _ HR1))
      as (Cn2 & Un2 & HC2 & HU2 & G2 & S2).
    exists Cn2, Un2. split; [ exact HC2 | split; [ exact HU2 | ] ].
    split; [ exact G2 | ].
    assert (Gn : (acc_next a <=
                  acc_next (List.fold_left
                              (fun a '(_, h) => traverse_handler env' h a)
                              handlers a))%positive).
    { pose proof (W4S.grows_fold (fun a '(_, h) => traverse_handler env' h a)
                    handlers a) as Gf.
      destruct Gf as (_ & _ & _ & _ & _ & Gf);
        [ intros a1 [k h] Hin; exact (proj2 W4S.grows_traverse h
                                        (Hhs _ Hin) env' a1) | exact Gf ]. }
    exact (sub_sets_trans _ _ _ _ _ _ _ _ S1 S2 Gn).
  - intros ap _ _ masks env a Hr. cbn [traverse].
    cbn [plain_rebuild_expr] in Hr. apply andb_true_iff in Hr as [Hc _].
    intros Cn Un HCm HUm G He HR.
    destruct (traverse_apply_step Cn Un HCm HUm env masks ap a G He HR Hc)
      as (Cn' & Un' & HC' & HU' & G' & S').
    exists Cn', Un'. auto.
  - intros ac _ _ masks env a _. cbn [traverse]. apply tgoal_fixed.
    intros Cn Un HCm HUm G He.
    exact (ag_apply_cont_deps Cn Un HCm HUm env ac a He G).
  - intros s arms _ _ masks env a _. cbn [traverse]. apply tgoal_fixed.
    intros Cn Un HCm HUm G He.
    exact (ag_traverse_switch Cn Un HCm HUm env s arms a He G).
  - intros _ _ masks env a _. cbn [traverse]. apply tgoal_fixed.
    intros Cn Un _ _ G _. exact G.
  - intros params md hb IH Hp Hv masks env a Hr.
    cbn [plain_handler] in Hp. cbn [valued_handler] in Hv.
    apply andb_true_iff in Hv as [_ Hv].
    cbn [plain_rebuild_handler] in Hr. cbn [traverse_handler].
    exact (IH Hp Hv masks env a Hr).
Qed.

End Term.

(* ======================================================================== *)
(* The preparation of the code and the code                                 *)
(* ======================================================================== *)

Lemma witness_deps_noRA (id : code_id) (rs : list node) (x : node) :
  ∀ (l : list (list node * node)) (a : acc),
  ∃ L, acc_facts (unknown_arity_witness_deps id rs x l a) = L ++ acc_facts a
       ∧ ∀ g, g ∈ L -> not_ret_acc g.
Proof.
  induction l as [ | [first w] rest IH]; intros a; [ exists []; split;
    [ reflexivity | intros g [] ] | ].
  cbn [unknown_arity_witness_deps].
  set (L1 := map (fun '(i, p) => Fact_parameter w i p) (indexed first)
             ++ [Fact_constructor w Field_code_id_of_call_witness
                   (Node_code_id id)]).
  assert (K1 : ∀ g, g ∈ L1 -> not_ret_acc g).
  { intros g Hg. unfold L1 in Hg. apply in_app_or in Hg as [Hg | Hg].
    - apply in_map_iff in Hg as ([i p] & <- & _). exact I.
    - destruct Hg as [<- | []]. exact I. }
  destruct rest as [ | [f' nw] rest'].
  - eexists. cbn [add_facts acc_facts]. rewrite app_assoc.
    split; [ reflexivity | ].
    intros g Hg. apply in_app_or in Hg as [Hg | Hg]; [ | exact (K1 g Hg) ].
    destruct Hg as [<- | Hg]; [ exact I | ].
    apply in_map_iff in Hg as ([i r] & <- & _). exact I.
  - destruct (fresh (add_facts L1 a)) as [v a2] eqn:Ev.
    assert (Hf2 : acc_facts a2 = L1 ++ acc_facts a)
      by (unfold fresh in Ev; injection Ev as _ <-; reflexivity).
    set (L2 := [Fact_constructor w (Field_return_of_call (Normal 0)) v;
                Fact_constructor v
                  (Field_call_witness Unknown_arity_code_pointer) nw]).
    destruct (IH (add_facts L2 a2)) as (L3 & E3 & K3).
    exists (L3 ++ L2 ++ L1). rewrite E3. cbn [add_facts acc_facts].
    rewrite Hf2, !app_assoc. split; [ reflexivity | ].
    intros g Hg. rewrite <- !app_assoc in Hg.
    apply in_app_or in Hg as [Hg | Hg]; [ exact (K3 g Hg) | ].
    apply in_app_or in Hg as [Hg | Hg]; [ | exact (K1 g Hg) ].
    destruct Hg as [<- | [<- | []]]; exact I.
Qed.

Lemma prepare_code_facts (id : code_id) (c : code) (a : acc) :
  ∃ L, acc_facts (prepare_code id c a) = L ++ acc_facts a
    ∧ (∀ g, g ∈ L -> not_ret_acc g)
    ∧ ∃ cd, acc_code_deps (prepare_code id c a) = (id, cd) :: acc_code_deps a
       ∧ ∀ p, p ∈ cd_exn cd :: cd_return cd ->
           ∃ b k, Fact_constructor b (Field_return_of_call k) p ∈ L.
Proof.
  unfold prepare_code.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs a1] eqn:E1.
  destruct (fresh a1) as [ex a2] eqn:E2.
  destruct (fresh a2) as [mc a3] eqn:E3.
  destruct (fresh_list (length (code_params_kinds c)) a3) as [ps a4] eqn:E4.
  pose proof (FlambdaReaperLeastProofs.AutoWidgets.fresh_list_spec
                (length (code_result_kinds c)) a) as (F1 & C1 & _).
  pose proof (FlambdaReaperLeastProofs.AutoWidgets.fresh_list_spec
                (length (code_params_kinds c)) a3) as (F4 & C4 & _).
  rewrite E1 in F1, C1. rewrite E4 in F4, C4. cbn [snd] in F1, C1, F4, C4.
  assert (F2 : acc_facts a2 = acc_facts a1 ∧ acc_code_deps a2 = acc_code_deps
    a1)
    by (unfold fresh in E2; injection E2 as _ <-; split; reflexivity).
  assert (F3 : acc_facts a3 = acc_facts a2 ∧ acc_code_deps a3 = acc_code_deps
    a2)
    by (unfold fresh in E3; injection E3 as _ <-; split; reflexivity).
  unfold create_known_arity_call_witness.
  destruct (fresh a4) as [kw a5] eqn:E5.
  assert (F5 : acc_facts a5 = acc_facts a4 ∧ acc_code_deps a5 = acc_code_deps
    a4)
    by (unfold fresh in E5; injection E5 as _ <-; split; reflexivity).
  set (Lk := map (fun '(i, p) => Fact_parameter kw i p) (indexed ps)
             ++ map (fun '(i, r) =>
                       Fact_constructor kw (Field_return_of_call (Normal i)) r)
                  (indexed rs)
             ++ [Fact_constructor kw (Field_return_of_call Exn) ex;
                 Fact_constructor kw Field_code_id_of_call_witness
                   (Node_code_id id)]).
  set (a6 := add_facts Lk a5).
  assert (Hu : ∃ Lu, acc_facts (snd (create_unknown_arity_call_witnesses id
                       (code_is_tupled c) (code_params_arity c) ps rs ex a6))
                     = Lu ++ acc_facts a6
                   ∧ (∀ g, g ∈ Lu -> not_ret_acc g)
                   ∧ acc_code_deps (snd (create_unknown_arity_call_witnesses id
                       (code_is_tupled c) (code_params_arity c) ps rs ex a6))
                     = acc_code_deps a6).
  { unfold create_unknown_arity_call_witnesses.
    destruct (code_is_tupled c).
    - unfold create_unknown_arity_tupled_call_witnesses. cbn [fresh fst snd].
      eexists. cbn [add_facts acc_facts acc_code_deps].
      split; [ reflexivity | split; [ | reflexivity ] ].
      intros g Hg. repeat (apply in_app_or in Hg as [Hg | Hg]).
      + apply in_map_iff in Hg as ([i r] & <- & _). exact I.
      + destruct Hg as [<- | [<- | [<- | []]]]; exact I.
      + apply in_map_iff in Hg as ([i p] & <- & _). exact I.
      + destruct Hg as [<- | [<- | []]]; exact I.
    - unfold create_unknown_arity_non_tupled_call_witnesses.
      match goal with
      | |- context [fresh_list ?n a6] =>
        pose proof (FlambdaReaperLeastProofs.AutoWidgets.fresh_list_spec n a6)
          as (G1 & G2 & _);
        destruct (fresh_list n a6) as [ws a7] eqn:E7
      end.
      cbn [snd] in G1, G2 |- *.
      destruct (witness_deps_noRA id rs ex
                  (combine (at_least_one_group
                              (group_by_parameter (code_params_arity c) ps))
                     ws) a7) as (L & EL & KL).
      exists L. rewrite EL, G1. split; [ reflexivity | split; [ exact KL | ] ].
      rewrite <- G2.
      clear. revert a7.
      induction (combine _ ws) as [ | [f w] l IH]; intros b;
        [ reflexivity | ].
      cbn [unknown_arity_witness_deps].
      destruct l as [ | [f' w'] l']; [ reflexivity | ].
      destruct (fresh _) as [v b2] eqn:Ev.
      rewrite IH. unfold fresh in Ev. injection Ev as _ <-. reflexivity. }
  destruct Hu as (Lu & EU & KU & CU).
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs ex a6) as [uw a7] eqn:E7.
  cbn [snd] in EU, CU.
  exists (Fact_any_source (Node_code_id id) :: Lu ++ Lk).
  cbn [add_code_dep add_fact add_facts acc_facts acc_code_deps].
  rewrite EU. cbn [a6 add_facts acc_facts]. rewrite (proj1 F5), F4, (proj1 F3),
    (proj1 F2), F1.
  split; [ rewrite ?app_assoc; reflexivity | split ].
  - intros g [<- | Hg]; [ exact I | ].
    apply in_app_or in Hg as [Hg | Hg]; [ exact (KU g Hg) | ].
    unfold Lk in Hg. repeat (apply in_app_or in Hg as [Hg | Hg]).
    + apply in_map_iff in Hg as ([i p] & <- & _). exact I.
    + apply in_map_iff in Hg as ([i r] & <- & _). exact I.
    + destruct Hg as [<- | [<- | []]]; exact I.
  - eexists. split.
    + rewrite CU. cbn [a6 add_facts acc_code_deps].
      rewrite (proj2 F5), C4, (proj2 F3), (proj2 F2), C1. reflexivity.
    + cbn [cd_exn cd_return]. intros p [<- | Hp].
      * exists kw, Exn. right. apply in_or_app. right. unfold Lk.
        apply in_or_app. right. apply in_or_app. right. left. reflexivity.
      * destruct (FlambdaReaperUnboxingRefinesWithin10ShapeProofs.indexed_of_in
                    rs p Hp) as (i & Hi).
        exists kw, (Normal i). right. apply in_or_app. right. unfold Lk.
        apply in_or_app. right. apply in_or_app. left.
        apply in_map_iff. exists (i, p). split; [ reflexivity | exact Hi ].
Qed.

Definition cons_ok (a : acc) : Prop :=
  ∀ id cd, (id, cd) ∈ acc_code_deps a ->
    ∀ p, p ∈ cd_exn cd :: cd_return cd ->
      ∃ b k, Fact_constructor b (Field_return_of_call k) p ∈ acc_facts a.

Lemma cons_ok_grows (a a' : acc) : W4S.grows a a' -> cons_ok a -> cons_ok a'.
Proof.
  intros (Gi & _ & _ & _ & Gc & _) H id cd Hin p Hp. rewrite Gc in Hin.
  destruct (H id cd Hin p Hp) as (b & k & Hf). exists b, k. exact (Gi _ Hf).
Qed.

Definition noRA (a : acc) : Prop := ∀ g, g ∈ acc_facts a -> not_ret_acc g.

Lemma prepare_fold (bs : list static_binding) :
  ∀ a, noRA a -> cons_ok a ->
  noRA (List.fold_left (fun a b => prepare_binding b a) bs a)
  ∧ cons_ok (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a H1 H2; [ exact (conj H1 H2) | ].
  cbn [List.fold_left]. apply IH.
  - destruct b as [id c | id | s const]; cbn [prepare_binding]; [ | exact H1
                                                                | exact H1 ].
    destruct (prepare_code_facts id c a) as (L & EF & K & _).
    intros g Hg. rewrite EF in Hg. apply in_app_or in Hg as [Hg | Hg];
      [ exact (K g Hg) | exact (H1 g Hg) ].
  - destruct b as [id c | id | s const]; cbn [prepare_binding]; [ | exact H2
                                                                | exact H2 ].
    destruct (prepare_code_facts id c a) as (L & EF & _ & cd & EC & Hc).
    intros id' cd' Hin p Hp. rewrite EC in Hin. rewrite EF.
    destruct Hin as [E | Hin].
    + injection E as <- <-. destruct (Hc p Hp) as (b & k & Hf).
      exists b, k. apply in_or_app. left. exact Hf.
    + destruct (H2 id' cd' Hin p Hp) as (b & k & Hf).
      exists b, k. apply in_or_app. right. exact Hf.
Qed.

Lemma RA_not_ret (Cn : node -> code_id -> Prop) (Un : node -> Prop)
    (L : list fact) (g : fact) : not_ret_acc g -> RA Cn Un L g.
Proof.
  intros H. destruct g as [ | | t f w | | | | | | | | ]; try exact I.
  destruct f; try exact I. destruct H.
Qed.

Lemma code_step (F0 : facts) (pdc : bool) (pres : should_preserve_direct_calls)
    (ids prepared : list code_id) (env : traverse_env) (id : code_id)
    (c : code) (a : acc) :
  plain_expr (code_body c) = true -> valued_params (code_body c) = true ->
  plain_rebuild_expr F0 sol pdc pres ids prepared [] (code_body c) = true ->
  cons_ok a ->
  tgoal env [] a (traverse_code env id c a).
Proof.
  intros Hp Hv Hr Hcons. destruct c as [params mc ret exn md body].
  cbn [code_body] in Hp, Hv, Hr. cbn [traverse_code].
  destruct (lookup id (acc_code_deps a)) as [cd | ] eqn:L;
    [ | apply tgoal_fixed; intros; assumption ].
  pose proof (lookup_in _ _ _ L) as Hin.
  intros Cn Un HCm HUm G He HR.
  set (b := add_facts _ a).
  assert (Gb : all_good Cn Un b)
    by exact (ag_code_aliases Cn Un HCm HUm id cd params mc a G Hin).
  assert (Eb : acc_next b = acc_next a) by reflexivity.
  assert (Ib : incl (acc_facts a) (acc_facts b))
    by (intros y Hy; apply in_or_app; right; exact Hy).
  assert (He' : env_okn Cn Un (code_env env id ret exn cd) b).
  { intros k ps p Hk Hp'. cbn [code_env FlambdaReaperTraversal.env_conts] in Hk.
    pose proof (proj1 (proj2 (proj2 (proj2 Gb))) id cd Hin) as Hcd.
    destruct Hk as [E | [E | []]]; injection E as <- <-.
    - destruct Hp' as [<- | []]. exact (Hcd _ (CH.in_cd_exn cd)).
    - exact (Hcd _ (CH.in_cd_return cd p Hp')). }
  assert (HR' : EnvR (code_env env id ret exn cd) [] (acc_facts b)).
  { intros k ps Lk. right. split; [ reflexivity | ].
    intros p Hp'. right; right.
    cbn [code_env FlambdaReaperTraversal.env_conts] in Lk.
    rewrite lookup_cons in Lk. rewrite lookup_cons in Lk.
    destruct (Pos.eqb k exn).
    - injection Lk as <-. destruct Hp' as [<- | []].
      destruct (Hcons id cd Hin (cd_exn cd) (or_introl eq_refl))
        as (b' & k' & Hf).
      exists b', k'. exact (Ib _ Hf).
    - destruct (Pos.eqb k ret); [ | discriminate Lk ].
      injection Lk as <-.
      destruct (Hcons id cd Hin p (or_intror Hp')) as (b' & k' & Hf).
      exists b', k'. exact (Ib _ Hf). }
  destruct (proj1 (reads_traverse F0 pdc pres ids prepared) body Hp Hv []
              (code_env env id ret exn cd) b Hr Cn Un HCm HUm Gb He' HR')
    as (Cn' & Un' & HC' & HU' & G' & S').
  exists Cn', Un'. split; [ exact HC' | split; [ exact HU' | ] ].
  split; [ exact G' | rewrite <- Eb; exact S' ].
Qed.

Lemma bindings_step (F0 : facts) (pdc : bool)
    (pres : should_preserve_direct_calls) (ids prepared : list code_id)
    (env : traverse_env) :
  ∀ bs a,
  forallb plain_binding bs = true ->
  forallb (fun b => match b with
                    | Bind_code _ c => valued_params (code_body c)
                    | Bind_deleted_code _ | Bind_symbol _ _ => true
                    end) bs = true ->
  forallb (fun b => match b with
                    | Bind_code _ c =>
                      plain_rebuild_expr F0 sol pdc pres ids prepared []
                        (code_body c)
                    | Bind_deleted_code _ | Bind_symbol _ _ => true
                    end) bs = true ->
  cons_ok a ->
  tgoal env [] a
    (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a Hp Hv Hr Hc.
  - apply tgoal_fixed. intros; assumption.
  - cbn [forallb] in Hp, Hv, Hr.
    apply andb_true_iff in Hp as [Hp1 Hp2].
    apply andb_true_iff in Hv as [Hv1 Hv2].
    apply andb_true_iff in Hr as [Hr1 Hr2].
    cbn [List.fold_left].
    assert (Gr : W4S.grows a (traverse_binding env b a)).
    { destruct b as [id c | id | s const]; cbn [traverse_binding];
        [ exact (W10S.grows_traverse_code env id c a Hp1)
        | apply W4S.grows_refl | apply W4S.grows_refl ]. }
    apply (tgoal_trans _ _ _ (traverse_binding env b a) _ Gr).
    + destruct b as [id c | id | s const]; cbn [traverse_binding];
        [ exact (code_step F0 pdc pres ids prepared env id c a Hp1 Hv1 Hr1 Hc)
        | apply tgoal_fixed; intros; assumption
        | apply tgoal_fixed; intros; assumption ].
    + exact (IH _ Hp2 Hv2 Hr2 (cons_ok_grows _ _ Gr Hc)).
Qed.

Lemma add_closure_dep_incl (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) : incl (acc_facts a) (acc_facts (add_closure_dep cds d a)).
Proof.
  unfold add_closure_dep. destruct (lookup _ cds).
  - intros y Hy. apply in_or_app. right. exact Hy.
  - destruct (fresh a) as [w b] eqn:E.
    assert (Eb : acc_facts b = acc_facts a)
      by (unfold fresh in E; injection E as _ <-; reflexivity).
    intros y Hy. cbn [add_facts acc_facts]. apply in_or_app. right.
    rewrite Eb. exact Hy.
Qed.

Lemma resolve_incl (syms : list symbol) (a : acc) :
  incl (acc_facts a) (acc_facts (resolve_delayed_deps syms a)).
Proof.
  unfold resolve_delayed_deps. cbv zeta. intros y Hy.
  cbn [add_facts acc_facts]. apply in_or_app. right.
  set (b := add_facts _ a).
  assert (Hb : y ∈ acc_facts b)
    by (unfold b; cbn [add_facts acc_facts]; apply in_or_app; right; exact Hy).
  generalize (acc_closure_deps b). intros l. clearbody b. revert b Hb.
  induction l as [ | d l IH]; intros b Hb; [ exact Hb | ].
  cbn [List.fold_left]. apply IH. apply add_closure_dep_incl. exact Hb.
Qed.

Lemma prepare_incl (bs : list static_binding) :
  ∀ a, incl (acc_facts a)
         (acc_facts (List.fold_left (fun a b => prepare_binding b a) bs a)).
Proof.
  induction bs as [ | b bs IH]; intros a; [ intros y Hy; exact Hy | ].
  cbn [List.fold_left]. intros y Hy. apply IH.
  destruct b as [id c | id | s const]; cbn [prepare_binding]; [ | exact Hy
                                                              | exact Hy ].
  destruct (prepare_code_facts id c a) as (L & EF & _). rewrite EF.
  apply in_or_app. right. exact Hy.
Qed.

Lemma all_good_empty (a : acc) :
  CH.uinv (fun _ => False) a -> noRA a ->
  all_good (fun _ _ => False) (fun _ => False) a.
Proof.
  intros Hu Hn. split; [ | split; [ | split; [ | split; [ | split ] ] ] ].
  - intros g Hg. split; [ | split ].
    + destruct g; cbn [goodC]; repeat split; try exact I;
        try (intros (? & []));
        try (intros ? []); try (intros []).
    + exact (RA_not_ret _ _ _ g (Hn g Hg)).
    + intros x Hx. exact (CH.ui_nodes _ _ Hu g x Hg Hx).
  - intros d Hd. split.
    + destruct (CH.ui_apply_deps _ _ Hu d _ Hd (or_introl eq_refl)) as [K _].
      split; [ intros (? & []) | split; [ intros [] | exact K ] ].
    + destruct (CH.ui_apply_deps _ _ Hu d _ Hd (or_intror (or_introl eq_refl)))
        as [K _].
      split; [ intros (? & []) | split; [ intros [] | exact K ] ].
  - intros d Hd. destruct (CH.ui_closure_deps _ _ Hu d Hd) as [K _].
    split; [ intros (? & []) | split; [ intros [] | exact K ] ].
  - intros id cd Hin x Hx. destruct (CH.ui_code_deps _ _ Hu id cd x Hin Hx)
      as [K _].
    split; [ intros (? & []) | split; [ intros [] | exact K ] ].
  - intros x id [].
  - intros x [].
Qed.

(* ======================================================================== *)
(* The unit                                                                 *)
(* ======================================================================== *)

Lemma uinv_prepare (bs : list static_binding) :
  ∀ a, CH.uinv (fun _ => False) a ->
  CH.uinv (fun _ => False)
    (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  induction bs as [ | b bs IH]; intros a Ha; [ exact Ha | ].
  cbn [List.fold_left]. apply IH.
  apply (CH.ext_close _ a); [ exact Ha | ].
  apply CH.ext_prepare_binding. lia.
Qed.

Lemma unit_reads (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) (pdc : bool) :
  top_ret = Node_made 1 ->
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) sol pdc (should_preserve_of_flag flag)
    e = true ->
  valued_unit e = true ->
  ∃ Cn Un, all_good Cn Un (FlambdaReaperCallingConventions.traverse_unit_acc
                             flag u e)
    ∧ Fact_any_usage top_ret
      ∈ acc_facts (FlambdaReaperCallingConventions.traverse_unit_acc flag u e).
Proof.
  intros Htop Hpu Hpr Hvu.
  unfold FlambdaReaperCallingConventions.traverse_unit_acc. cbv zeta.
  set (a1 := add_fact (Fact_any_source Node_all_constants) empty_acc).
  assert (Hinv1 : CH.uinv (fun _ => False) a1).
  { apply (CH.ext_close _ empty_acc); [ exact CH.uinv_empty | ].
    apply CH.ext_add_fact; [ | intros ? ? ?; discriminate ].
    intros y [<- | []]. apply CH.ok_not_made. intros k; discriminate. }
  destruct (CH.uinv_fresh _ a1 Hinv1) as (Hinv2 & Hr).
  destruct (fresh a1) as [r a2] eqn:E2.
  assert (Er : r = Node_made 1 ∧ acc_next a2 = 2%positive
               ∧ acc_facts a2 = [Fact_any_source Node_all_constants]
               ∧ acc_code_deps a2 = [] ∧ acc_apply_deps a2 = []
               ∧ acc_closure_deps a2 = [])
    by (unfold fresh in E2; injection E2 as <- <-; repeat split).
  destruct Er as (-> & N2 & F2 & C2 & A2 & L2).
  cbn [fst snd] in Hinv2, Hr.
  destruct (CH.uinv_fresh _ a2 Hinv2) as (Hinv3 & Hex).
  destruct (fresh a2) as [ex a3] eqn:E3.
  assert (Ex : ex = Node_made 2 ∧ acc_next a3 = 3%positive
               ∧ acc_facts a3 = [Fact_any_source Node_all_constants]
               ∧ acc_code_deps a3 = [] ∧ acc_apply_deps a3 = []
               ∧ acc_closure_deps a3 = []).
  { unfold fresh in E3. injection E3 as <- <-. rewrite N2, F2, C2, A2, L2.
    repeat split. }
  destruct Ex as (-> & N3 & F3 & C3 & A3 & L3).
  cbn [fst snd] in Hinv3, Hex.
  cbv beta iota zeta.
  set (a4 := add_fact (Fact_any_usage (Node_made 2)) a3).
  assert (Hinv4 : CH.uinv (fun _ => False) a4).
  { apply (CH.ext_close _ a3); [ exact Hinv3 | ].
    apply CH.ext_add_fact; [ | intros ? ? ?; discriminate ].
    intros y [<- | []]. apply CH.ok_good. exact Hex. }
  assert (F4 : acc_facts a4 = [Fact_any_usage (Node_made 2);
                               Fact_any_source Node_all_constants])
    by (unfold a4; cbn; rewrite F3; reflexivity).
  assert (N4 : acc_next a4 = 3%positive) by exact N3.
  assert (C4 : acc_code_deps a4 = []) by exact C3.
  assert (Hn4 : noRA a4)
    by (intros g Hg; rewrite F4 in Hg; destruct Hg as [<- | [<- | []]];
        exact I).
  assert (Hc4 : cons_ok a4) by (intros id cd Hin; rewrite C4 in Hin;
                                destruct Hin).
  match goal with
  | |- ∃ Cn Un, all_good Cn Un (resolve_delayed_deps ?syms
         (add_fact _ (traverse ?env e a4))) ∧ _ =>
    set (env0 := env); set (syms0 := syms)
  end.
  assert (Henv0 : ∀ a, (3 <= acc_next a)%positive ->
            env_okn (fun _ _ => False) (fun _ => False) env0 a).
  { intros a Ha k ps p Hk Hp. cbn [env0 FlambdaReaperTraversal.env_conts] in Hk.
    split; [ intros (? & []) | split; [ intros [] | ] ].
    destruct Hk as [E | [E | []]]; injection E as <- <-;
      destruct Hp as [<- | []]; apply ml_made; lia. }
  assert (HR0 : ∀ L, Fact_any_usage (Node_made 2) ∈ L -> EnvR env0 [] L).
  { intros L HL k ps Lk. right. split; [ reflexivity | ].
    cbn [env0 FlambdaReaperTraversal.env_conts] in Lk.
    rewrite lookup_cons in Lk. rewrite lookup_cons in Lk.
    intros p Hp. destruct (Pos.eqb k (unit_exn u)).
    - injection Lk as <-. destruct Hp as [<- | []]. right; left. exact HL.
    - destruct (Pos.eqb k (unit_return u)); [ | discriminate Lk ].
      injection Lk as <-. destruct Hp as [<- | []]. left. symmetry. exact Htop.
        }
  (* the traversal of the term, from an accumulator with the code
     prepared *)
  assert (Body : ∀ (body : expr) (a : acc),
            plain_expr body = true -> valued_params body = true ->
            plain_rebuild_expr (traverse_unit flag u e) sol pdc
              (should_preserve_of_flag flag) (static_names code_ids_bound e)
              (unit_code_ids_prepared e) [] body = true ->
            ∀ Cn Un, (∀ x id, Cn x id -> ∃ m, x = Node_made m) ->
            (∀ x, Un x -> ∃ m, x = Node_made m) ->
            all_good Cn Un a -> env_okn Cn Un env0 a ->
            EnvR env0 [] (acc_facts a) ->
            ∃ Cn' Un', all_good Cn' Un'
              (resolve_delayed_deps syms0
                 (add_fact (Fact_any_usage (Node_made 1))
                    (traverse env0 body a)))
              ∧ Fact_any_usage top_ret
                ∈ acc_facts (resolve_delayed_deps syms0
                               (add_fact (Fact_any_usage (Node_made 1))
                                  (traverse env0 body a)))).
  { intros body a Hp Hv Hrr Cn Un HCm HUm G He HR.
    destruct (proj1 (reads_traverse (traverse_unit flag u e) pdc
                       (should_preserve_of_flag flag)
                       (static_names code_ids_bound e)
                       (unit_code_ids_prepared e))
                body Hp Hv [] env0 a Hrr Cn Un HCm HUm G He HR)
      as (Cn' & Un' & HC' & HU' & G' & S').
    pose proof (proj1 W4S.grows_traverse body Hp env0 a) as Gr.
    destruct (transfer _ _ _ _ env0 [] a _ S' Gr He HR) as [He' _].
    exists Cn', Un'. split.
    - apply (ag_resolve Cn' Un' HC' HU'). apply ag_add; [ exact G' | ].
      intros g [<- | []].
      assert (N1 : okn Cn' Un' (traverse env0 body a) (Node_made 1)).
      { apply (He' (unit_return u) [Node_made 1]); [ | left; reflexivity ].
        right. left. reflexivity. }
      destruct (fgood_of_okn Cn' Un' (traverse env0 body a)
                  (Fact_any_usage (Node_made 1)))
        as (K1 & K2 & K3).
      + intros y [<- | []]. exact N1.
      + exact I.
      + exact (conj K1 (conj (K2 _) K3)).
    - apply resolve_incl. left. rewrite Htop. reflexivity. }
  destruct e as [x kind d body | bindings body | k h body | hs body | ap | ac
                | s arms | ];
    try (apply (Body _ a4 Hpu Hvu Hpr (fun _ _ => False) (fun _ => False)
                  (fun _ _ H => False_ind _ H) (fun _ H => False_ind _ H)
                  (all_good_empty a4 Hinv4 Hn4)
                  (Henv0 a4 ltac:(rewrite N4; lia))
                  (HR0 (acc_facts a4)
                     ltac:(rewrite F4; left; reflexivity)))).
  (* the unit binds code *)
  cbn [plain_unit] in Hpu. apply andb_true_iff in Hpu as [Hpu Hb].
  apply andb_true_iff in Hpu as [Hbs _].
  cbn [valued_unit] in Hvu. apply andb_true_iff in Hvu as [Hvbs Hvb].
  unfold plain_rebuild in Hpr. cbv zeta in Hpr.
  apply andb_true_iff in Hpr as [Hrbs Hrb].
  cbn [traverse].
  rewrite (W11I.static_fold_plain env0 bindings _ Hbs).
  set (aP := List.fold_left (fun a b => prepare_binding b a) bindings a4).
  pose proof (uinv_prepare bindings a4 Hinv4) as HinvP. fold aP in HinvP.
  destruct (prepare_fold bindings a4 Hn4 Hc4) as [HnP HcP].
  fold aP in HnP, HcP.
  assert (NP : (3 <= acc_next aP)%positive).
  { pose proof (CH.ui_nodes _ _ HinvP (Fact_any_usage (Node_made 2))
                  (Node_made 2)) as K.
    assert (Hin : Fact_any_usage (Node_made 2) ∈ acc_facts aP)
      by (apply prepare_incl; rewrite F4; left; reflexivity).
    specialize (K Hin (or_introl eq_refl) 2%positive eq_refl). lia. }
  pose proof (all_good_empty aP HinvP HnP) as GP.
  assert (HRP : EnvR env0 [] (acc_facts aP))
    by (apply HR0; apply prepare_incl; rewrite F4; left; reflexivity).
  pose proof (bindings_step (traverse_unit flag u (Let_static bindings body))
                pdc (should_preserve_of_flag flag)
                (static_names code_ids_bound (Let_static bindings body))
                (unit_code_ids_prepared (Let_static bindings body)) env0
                bindings aP Hbs Hvbs Hrbs HcP
                (fun _ _ => False) (fun _ => False)
                (fun _ _ H => False_ind _ H) (fun _ H => False_ind _ H)
                GP (Henv0 aP NP) HRP)
    as (Cn1 & Un1 & HC1 & HU1 & G1 & S1).
  assert (Gr : W4S.grows aP (List.fold_left
                               (fun a b => traverse_binding env0 b a)
                               bindings aP)).
  { apply W4S.grows_fold. intros a' b Hin.
    rewrite forallb_forall in Hbs. specialize (Hbs b Hin).
    destruct b as [id c | id | s' const]; cbn [traverse_binding];
      [ exact (W10S.grows_traverse_code env0 id c a' Hbs)
      | apply W4S.grows_refl | apply W4S.grows_refl ]. }
  destruct (transfer _ _ _ _ env0 [] aP _ S1 Gr (Henv0 aP NP) HRP)
    as [He1 HR1].
  exact (Body body _ Hb Hvb Hrb Cn1 Un1 HC1 HU1 G1 He1 HR1).
Qed.

End Reads.

(* ======================================================================== *)
(* In a least solution                                                      *)
(* ======================================================================== *)

Lemma fol_alias (L : list fact) (x y : node) :
  (x, y) ∈ f_alias (facts_of_list L) -> Fact_alias x y ∈ L.
Proof.
  intros H. cbn [facts_of_list f_alias] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <-. exact Hf.
Qed.

Lemma fol_propagate (L : list fact) (c x y : node) :
  (c, x, y) ∈ f_propagate (facts_of_list L) -> Fact_propagate c x y ∈ L.
Proof.
  intros H. cbn [facts_of_list f_propagate] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma fol_if_any_source (L : list fact) (c x y : node) :
  (c, x, y) ∈ f_alias_if_any_source (facts_of_list L) ->
  Fact_alias_if_any_source c x y ∈ L.
Proof.
  intros H. cbn [facts_of_list f_alias_if_any_source] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma fol_parameter (L : list fact) (b : node) (i : nat) (t : node) :
  (b, i, t) ∈ f_parameter (facts_of_list L) -> Fact_parameter b i t ∈ L.
Proof.
  intros H. cbn [facts_of_list f_parameter] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma fol_constructor (L : list fact) (b : node) (f : field) (x : node) :
  (b, f, x) ∈ f_constructor (facts_of_list L) -> Fact_constructor b f x ∈ L.
Proof.
  intros H. cbn [facts_of_list f_constructor] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma fol_accessor (L : list fact) (t : node) (f : field) (b : node) :
  (t, f, b) ∈ f_accessor (facts_of_list L) -> Fact_accessor t f b ∈ L.
Proof.
  intros H. cbn [facts_of_list f_accessor] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma fol_argument (L : list fact) (x : node) (i : nat) (b : node) :
  (x, i, b) ∈ f_argument (facts_of_list L) -> Fact_argument x i b ∈ L.
Proof.
  intros H. cbn [facts_of_list f_argument] in H.
  apply in_flat_map in H as (fct & Hf & Hi).
  destruct fct; cbn in Hi; try contradiction.
  destruct Hi as [Hi | []]. injection Hi as <- <- <-. exact Hf.
Qed.

Lemma to_fol (L : list fact) (g : fact) (B : Type) (sel : fact -> list B)
    (y : B) : g ∈ L -> y ∈ sel g -> y ∈ flat_map sel L.
Proof. intros H1 H2. apply in_flat_map. exists g. exact (conj H1 H2). Qed.

Lemma unread_of_good (sol : solution) (top_ret : node)
    (Cn : node -> code_id -> Prop) (Un : node -> Prop) (L : list fact)
    (x : node) :
  (∀ g, g ∈ L -> goodC Cn Un g) -> Un x ->
  unread (facts_of_list L) x = true.
Proof.
  intros H Hx.
  assert (Ne : ∀ y, ~ Un y -> node_eqb y x = false).
  { intros y Hy. destruct (node_eqb y x) eqn:E; [ | reflexivity ].
    apply node_eqb_eq in E. subst y. contradiction. }
  unfold unread. repeat (apply andb_true_iff; split); apply forallb_forall.
  - intros [[t f] b] Hin. apply fol_accessor in Hin. cbv beta iota.
    rewrite (Ne b (proj2 (H _ Hin))). reflexivity.
  - intros [[fr i] b] Hin. apply fol_argument in Hin. cbv beta iota.
    destruct (H _ Hin) as [K1 K2]. rewrite (Ne fr K1), (Ne b K2).
    reflexivity.
  - intros [t fr] Hin. apply fol_alias in Hin. cbv beta iota.
    rewrite (Ne fr (proj2 (H _ Hin))). reflexivity.
  - intros [[c t] fr] Hin. apply fol_propagate in Hin. cbv beta iota.
    rewrite (Ne fr (proj2 (H _ Hin))). reflexivity.
  - intros [[c t] fr] Hin. apply fol_if_any_source in Hin. cbv beta iota.
    rewrite (Ne fr (proj2 (H _ Hin))). reflexivity.
  - intros [[b f] fr] Hin. apply fol_constructor in Hin. cbv beta iota.
    rewrite (Ne fr (proj2 (H _ Hin))). reflexivity.
Qed.

(* The tables need only be closed. *)
Lemma plain_reads_g (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  closed (fun _ => false) (graph_of_facts (traverse_unit flag u e))
    (solution_of_tables T) ->
  valued_unit e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w).
Proof.
  intros Hpu Hpr Hcl Hvu.
  set (S := solution_of_tables T).
  destruct (unit_reads S (Node_made 1) flag u e pdc eq_refl Hpu Hpr Hvu)
    as (Cn & Un & G & Htop).
  rewrite FlambdaReaperCallingConventions.traverse_unit_acc_facts in Hcl |- *.
  set (A := FlambdaReaperCallingConventions.traverse_unit_acc flag u e)
    in *.
  destruct G as (G1 & _).
  assert (Gc : ∀ g, g ∈ acc_facts A -> goodC Cn Un g)
    by (intros g Hg; exact (proj1 (G1 g Hg))).
  set (Fl := facts_of_list (acc_facts A)) in *.
  assert (Hany : ∀ x, Fact_any_usage x ∈ acc_facts A ->
            s_has_usage S x = true).
  { intros x Hx. apply (has_usage_any _ _ _ Hcl).
    apply (any_usage_input _ _ _ Hcl). cbn [graph_of_facts g_any_usage].
    exact (to_fol _ _ _ (fun fct => match fct with
                                     | Fact_any_usage x => [x]
                                     | _ => []
                                     end) x Hx (or_introl eq_refl)). }
  exists (fun w => ∃ id, s_has_usage S (Node_code_id id) = false ∧ Cn w id).
  split.
  - intros w (id & Hid & Hw).
    split; [ | split; [ | split; [ | split; [ | split; [ | split ] ] ] ] ].
    + intros fr Hin. apply fol_alias in Hin. apply (proj1 (Gc _ Hin)).
      exists id. exact Hw.
    + intros c fr Hin. apply fol_propagate in Hin.
      rewrite (proj1 (Gc _ Hin) id Hw). exact Hid.
    + intros c fr Hin. apply fol_if_any_source in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros i t Hin. apply fol_parameter in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros b i Hin. apply fol_parameter in Hin.
      apply (proj2 (Gc _ Hin)). exists id. exact Hw.
    + intros f fr Hin. apply fol_constructor in Hin.
      apply (proj1 (Gc _ Hin)). exists id. exact Hw.
    + intros f b Hin. apply fol_accessor in Hin.
      exists id. split; [ exact Hid | exact (proj1 (Gc _ Hin) id Hw) ].
  - intros to_ f w Hin Hf. apply fol_accessor in Hin.
    destruct (G1 _ Hin) as (_ & Ra & _).
    destruct f; try discriminate Hf. cbn [RA] in Ra.
    destruct Ra as [H | [H | [H | [(b & k & H) | [H | [(id & H1 & H2)
                   | (c & nw & H1 & H2 & H3)]]]]]].
    + left. exact H.
    + left. subst to_. exact (Hany _ Htop).
    + left. exact (Hany _ H).
    + right; left. unfold is_return_node. apply existsb_exists.
      exists (b, Field_return_of_call k, to_). split.
      * exact (to_fol _ _ _ (fun fct => match fct with
                                        | Fact_constructor b f x => [(b, f, x)]
                                        | _ => []
                                        end) _ H (or_introl eq_refl)).
      * cbn. apply node_eqb_refl.
    + right; right; left. exact (unread_of_good S (Node_made 1) Cn Un _ to_ Gc
      H).
    + destruct (s_has_usage S (Node_code_id id)) eqn:Eh.
      * left. apply (has_usage_any _ _ _ Hcl).
        apply (any_usage_use _ _ _ Hcl (Node_code_id id) to_ Eh).
        cbn [graph_of_facts g_use].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_use x y => [(x, y)]
                                         | _ => []
                                         end) _ H1 (or_introl eq_refl)).
      * right; right; right. exists id. split; [ exact Eh | exact H2 ].
    + left.
      pose proof (Hany c H1) as Hc.
      assert (Hn : s_has_usage S nw = true).
      { apply (has_usage_accessor _ _ _ Hcl c Field_code_id_of_call_witness
                 nw Hc).
        cbn [graph_of_facts g_accessor].
        exact (to_fol _ _ _ (fun fct => match fct with
                                         | Fact_accessor x f y => [(x, f, y)]
                                         | _ => []
                                         end) _ H2 (or_introl eq_refl)). }
      apply (has_usage_accessor _ _ _ Hcl nw
               (Field_call_witness Unknown_arity_code_pointer) to_ Hn).
      cbn [graph_of_facts g_accessor].
      exact (to_fol _ _ _ (fun fct => match fct with
                                       | Fact_accessor x f y => [(x, f, y)]
                                       | _ => []
                                       end) _ H3 (or_introl eq_refl)).
Qed.

Theorem plain_reads (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e : expr) (T : tables) (pdc : bool) :
  plain_unit e = true ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e = true ->
  least_solution (fun _ => false) (traverse_unit flag u e) T ->
  valued_unit e = true ->
  ∃ Dn : node -> Prop,
    (∀ w, Dn w ->
       (∀ fr, (w, fr) ∈ f_alias (traverse_unit flag u e) -> False)
       ∧ (∀ c fr, (c, w, fr) ∈ f_propagate (traverse_unit flag u e) ->
            s_has_usage (solution_of_tables T) c = false)
       ∧ (∀ c fr, (c, w, fr) ∈ f_alias_if_any_source (traverse_unit flag u e)
            -> False)
       ∧ (∀ i t, (w, i, t) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ b i, (b, i, w) ∈ f_parameter (traverse_unit flag u e) -> False)
       ∧ (∀ f fr, (w, f, fr) ∈ f_constructor (traverse_unit flag u e) -> False)
       ∧ (∀ f b, (w, f, b) ∈ f_accessor (traverse_unit flag u e) -> Dn b))
    ∧ (∀ to_ f w, (to_, f, w) ∈ f_accessor (traverse_unit flag u e) ->
         is_return_field f = true ->
         s_has_usage (solution_of_tables T) to_ = true
         ∨ is_return_node (traverse_unit flag u e) to_ = true
         ∨ unread (traverse_unit flag u e) to_ = true ∨ Dn w).
Proof.
  intros Hpu Hpr Hleast.
  exact (plain_reads_g flag u e T pdc Hpu Hpr
           (FlambdaReaperLeastProofs.least_closed _ _ _ Hleast)).
Qed.
